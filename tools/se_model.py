"""Move-level rank network (SE): position + played move -> logits over the 10 rank levels.

Residual trunk on the 19x19 board; the level logits of a move are the per-point logits at the played point
(a pass uses a pooled head) plus a per-position bias from global pooling.  Summing the log-softmax over all
moves of a player gives the question-level log-likelihood of each level.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from se_data import NPLANES, NSCAL, NN

NLEV = 10


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(c)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(c)
        nn.init.zeros_(self.b2.weight)

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return F.relu(x + y)


class GlobalPoolBlock(nn.Module):
    """KataGo-style global pooling bias: lets every point see whole-board context."""
    def __init__(self, c, g=32):
        super().__init__()
        self.cg = nn.Conv2d(c, g, 1, bias=False)
        self.bg = nn.BatchNorm2d(g)
        self.fc = nn.Linear(2 * g, c)

    def forward(self, x):
        g = F.relu(self.bg(self.cg(x)))
        pooled = torch.cat([g.mean((2, 3)), g.amax((2, 3))], 1)
        return x + self.fc(pooled)[:, :, None, None]


class SENet(nn.Module):
    def __init__(self, channels=128, blocks=10):
        super().__init__()
        cin = NPLANES + NSCAL + 1
        self.inp = nn.Conv2d(cin, channels, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        layers = []
        for i in range(blocks):
            layers.append(Block(channels))
            if i in (blocks // 2 - 1, blocks - 2):
                layers.append(GlobalPoolBlock(channels))
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Conv2d(channels, channels // 2, 1, bias=False)
        self.hbn = nn.BatchNorm2d(channels // 2)
        self.spatial = nn.Conv2d(channels // 2, NLEV, 1)
        self.glob = nn.Linear(2 * channels, NLEV)
        self.passfc = nn.Linear(2 * channels, NLEV)
        self.config = dict(channels=channels, blocks=blocks)

    def forward(self, planes, scal, act):
        """planes uint8 (B, NPLANES, 361), scal float (B, NSCAL), act int64 (B,) -> logits (B, NLEV)."""
        B = planes.shape[0]
        x = planes.view(B, NPLANES, 19, 19).to(scal.dtype)
        s = scal[:, :, None, None].expand(B, NSCAL, 19, 19)
        ones = torch.ones(B, 1, 19, 19, device=x.device, dtype=x.dtype)
        x = torch.cat([x, s, ones], 1).contiguous(memory_format=torch.channels_last)
        h = F.relu(self.bn(self.inp(x)))
        h = self.trunk(h)
        g = torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1)
        sp = self.spatial(F.relu(self.hbn(self.head(h)))).flatten(2)          # (B, NLEV, 361)
        sp = torch.cat([sp, self.passfc(g).unsqueeze(2)], 2)                   # (B, NLEV, 362)
        idx = act.view(B, 1, 1).expand(B, NLEV, 1)
        return sp.gather(2, idx).squeeze(2) + self.glob(g)


class StyleNet(nn.Module):
    """Style embedding of single moves: trunk as in SENet; the embedding of a move combines the trunk features at the
    played point with the pooled whole-board features.  A game's embedding is the mean over its moves."""

    def __init__(self, channels=128, blocks=10, dim=128):
        super().__init__()
        cin = NPLANES + NSCAL + 1
        self.inp = nn.Conv2d(cin, channels, 3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        layers = []
        for i in range(blocks):
            layers.append(Block(channels))
            if i in (blocks // 2 - 1, blocks - 2):
                layers.append(GlobalPoolBlock(channels))
        self.trunk = nn.Sequential(*layers)
        self.pass_vec = nn.Parameter(torch.zeros(channels))
        self.mlp = nn.Sequential(nn.Linear(3 * channels, 512), nn.ReLU(inplace=True), nn.Linear(512, dim))
        self.config = dict(channels=channels, blocks=blocks, dim=dim)

    def forward(self, planes, scal, act):
        """-> per-move embeddings (B, dim), not normalised."""
        B = planes.shape[0]
        x = planes.view(B, NPLANES, 19, 19).to(scal.dtype)
        s = scal[:, :, None, None].expand(B, NSCAL, 19, 19)
        ones = torch.ones(B, 1, 19, 19, device=x.device, dtype=x.dtype)
        x = torch.cat([x, s, ones], 1).contiguous(memory_format=torch.channels_last)
        h = self.trunk(F.relu(self.bn(self.inp(x))))
        g = torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1)
        flat = h.flatten(2)                                                    # (B, C, 361)
        flat = torch.cat([flat, self.pass_vec.view(1, -1, 1).expand(B, -1, 1).to(flat.dtype)], 2)
        pt = flat.gather(2, act.view(B, 1, 1).expand(B, flat.shape[1], 1)).squeeze(2)
        return self.mlp(torch.cat([pt, g], 1))


class CosFace(nn.Module):
    """Large-margin cosine classifier over the training players."""

    def __init__(self, dim, n_classes, s=30.0, m=0.25):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n_classes, dim) * 0.01)
        self.s, self.m = s, m

    def forward(self, emb, y=None):
        cos = F.normalize(emb.float(), dim=1) @ F.normalize(self.w.float(), dim=1).t()
        if y is not None:
            cos = cos - self.m * F.one_hot(y, cos.shape[1]).float()
        return self.s * cos


def ordinal_targets(y, smooth=0.1):
    """Soft targets: 1 - smooth on the true level, smooth / 2 on each neighbour (all of it on the one neighbour
    at the ends)."""
    B = y.shape[0]
    t = torch.zeros(B, NLEV, device=y.device)
    t.scatter_(1, y.view(-1, 1), 1.0 - smooth)
    lo = (y - 1).clamp(min=0)
    hi = (y + 1).clamp(max=NLEV - 1)
    w_lo = torch.where(y == 0, torch.zeros_like(y, dtype=torch.float), torch.full_like(y, smooth / 2, dtype=torch.float))
    w_hi = torch.where(y == NLEV - 1, torch.zeros_like(y, dtype=torch.float), torch.full_like(y, smooth / 2, dtype=torch.float))
    w_lo = torch.where(y == NLEV - 1, torch.full_like(w_lo, smooth), w_lo)
    w_hi = torch.where(y == 0, torch.full_like(w_hi, smooth), w_hi)
    t.scatter_add_(1, lo.view(-1, 1), w_lo.view(-1, 1))
    t.scatter_add_(1, hi.view(-1, 1), w_hi.view(-1, 1))
    return t
