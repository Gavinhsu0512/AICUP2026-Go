"""Train the style network for player identification.  GPU; resumable; stops at a set time.

    <env python> tools/style_train.py --run st1 --stop-at 08:30 [--budget-hours 8] [--init se1]
Batches: G games of G different training players, M moves of the player from each game (a few from the opening,
the rest anywhere); a game's embedding is the mean of its move embeddings; CosFace loss over the ~7,200 players.
--init <se run> starts the trunk from that rank network's best.pt.
Validation on the labelled candidate pool se_data/pid_pub_cand.npz (players never trained on): per player
80 reference games and queries of 1 / 5 / 10 other games, and 10 references with queries of 1 / 3 / 5 games;
cosine between the mean (normalised) game embeddings, competition score = top-5 with e^-(rank-1).
"""
import argparse
import datetime as dt
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'tools'))
from aicup_common import Logger, keep_awake  # noqa: E402
from se_data import NN, NPLANES, NSCAL, apply_sym, samples_at  # noqa: E402
from se_model import CosFace, StyleNet  # noqa: E402

DATA = os.path.join(HERE, 'se_data')
DECAY = [1.0, math.exp(-1), math.exp(-2), math.exp(-3), math.exp(-4)]
log = None


def pick_moves(side, rng, m, n_open=6, open_t=40):
    """m move indices (sorted) of the player: up to n_open from the first open_t moves, the rest anywhere."""
    if len(side) == 0:
        return side
    early = side[side < open_t]
    k = min(n_open, len(early), m)
    a = rng.choice(early, k, replace=False) if k else np.zeros(0, side.dtype)
    rest = np.setdiff1d(side, a)
    need = m - k
    b = rng.choice(rest, need, replace=len(rest) < need) if len(rest) else rng.choice(side, need, replace=True)
    return np.sort(np.concatenate([a, b]))


class StyleStream(torch.utils.data.IterableDataset):
    """Batches of G games: G // K different training players with K games each (K = per_player), M moves of the
    player from every game.  sym: one random board symmetry per game."""

    def __init__(self, games, moves, seed, per_player=1, sym=False):
        super().__init__()
        self.G, self.M, self.seed, self.K, self.sym = games, moves, seed, per_player, sym

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info else 0
        a = {k: np.load(os.path.join(DATA, 'train', k + '.npy'), mmap_mode='r')
             for k in ('moves', 'colors', 'offsets', 'hd', 'who', 'player')}
        off = np.asarray(a['offsets'])
        moves, colors = a['moves'], a['colors']
        hd, who, player = np.asarray(a['hd']), np.asarray(a['who']), np.asarray(a['player'])
        order = np.argsort(player, kind='stable')
        n_players = int(player.max()) + 1
        bounds = np.searchsorted(player[order], np.arange(n_players + 1))
        rng = np.random.default_rng(self.seed * 7919 + wid)
        G, M, K = self.G, self.M, self.K
        P = G // K
        assert P * K == G

        def usable(g):
            s, e = int(off[g]), int(off[g + 1])
            col = np.asarray(colors[s:e])
            side = np.flatnonzero(col == who[g])
            return (g, s, e, col, side) if len(side) else None

        while True:
            planes = np.zeros((G * M, NPLANES, NN), np.uint8)
            scal = np.zeros((G * M, NSCAL), np.float32)
            act = np.zeros(G * M, np.int64)
            labels = np.zeros(G, np.int64)
            ps = rng.choice(n_players, P, replace=False)
            k = 0
            gi = 0
            for p in ps:
                p = int(p)
                picks = None
                for _ in range(50):
                    lo, hi = int(bounds[p]), int(bounds[p + 1])
                    if hi > lo:
                        gs = order[rng.choice(np.arange(lo, hi), K, replace=hi - lo < K)]
                        picks = [usable(int(g)) for g in gs]
                        if all(x is not None for x in picks):
                            break
                    picks = None
                    p = int(rng.integers(n_players))
                if picks is None:
                    raise RuntimeError('no usable training games found')
                for g, s, e, col, side in picks:
                    ts = pick_moves(side, rng, M)
                    # samples_at needs increasing distinct positions; repeated indices are copied afterwards
                    mv = np.asarray(moves[s:e])
                    uniq, cnt = np.unique(ts, return_counts=True)
                    k0 = k
                    k = samples_at(mv, col, int(hd[g]), uniq, planes, scal, act, start=k)
                    if (cnt > 1).any():                       # duplicate the repeated positions
                        reps = np.repeat(np.arange(k0, k), cnt)
                        planes[k0:k0 + M] = planes[reps].copy()
                        scal[k0:k0 + M] = scal[reps].copy()
                        act[k0:k0 + M] = act[reps].copy()
                    k = k0 + M
                    if self.sym:
                        apply_sym(planes[k0:k], act[k0:k], np.full(M, rng.integers(8)))
                    labels[gi] = p
                    gi += 1
            yield torch.from_numpy(planes), torch.from_numpy(scal), torch.from_numpy(act), torch.from_numpy(labels)


def supcon_loss(ge, y, tau):
    """Supervised contrastive loss between the game embeddings of a batch (positives: games of the same player)."""
    zn = F.normalize(ge, dim=1)
    sim = zn @ zn.t() / tau
    eye = torch.eye(len(y), dtype=torch.bool, device=ge.device)
    sim = sim.masked_fill(eye, -1e9)
    pos = (y[:, None] == y[None, :]) & ~eye
    has = pos.any(1)
    if not bool(has.any()):
        return sim.new_zeros(())
    lse_all = torch.logsumexp(sim, 1)
    lse_pos = torch.logsumexp(sim.masked_fill(~pos, -1e9), 1)
    return (lse_all - lse_pos)[has].mean()


# ---------------------------------------------------------------- validation
@torch.no_grad()
def game_embeddings(model, dev, a, games, max_moves=120, bs=4096):
    """Mean move embedding (normalised) of the player's first max_moves moves, for each game index in ``games``."""
    model.eval()
    cap = 30000
    planes = np.zeros((cap, NPLANES, NN), np.uint8)
    scal = np.zeros((cap, NSCAL), np.float32)
    act = np.zeros(cap, np.int64)
    owner = np.zeros(cap, np.int64)
    dim = model.config['dim']
    out = np.zeros((len(games), dim), np.float32)
    cnt = np.zeros(len(games), np.int64)
    gi = 0
    while gi < len(games):
        k = 0
        while gi < len(games) and k < cap - 400:
            g = games[gi]
            s, e = int(a['offsets'][g]), int(a['offsets'][g + 1])
            col = a['colors'][s:e]
            side = np.flatnonzero(col == a['who'][g])[:max_moves]
            k1 = samples_at(a['moves'][s:e], col, int(a['hd'][g]), side, planes, scal, act, start=k)
            owner[k:k1] = gi
            k = k1
            gi += 1
        for b0 in range(0, k, bs):
            b1 = min(k, b0 + bs)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
                em = model(torch.from_numpy(planes[b0:b1]).to(dev), torch.from_numpy(scal[b0:b1]).to(dev),
                           torch.from_numpy(act[b0:b1]).to(dev))
            em = em.float().cpu().numpy()
            np.add.at(out, owner[b0:b1], em)
            np.add.at(cnt, owner[b0:b1], 1)
    model.train()
    out /= np.maximum(cnt, 1)[:, None]
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
    return out


def _norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def ident_scores(emb, player, n_ref, sizes, seed=0):
    rng = np.random.default_rng(seed)
    players = np.unique(player)
    refs, rest = [], []
    for p in players:
        idx = rng.permutation(np.flatnonzero(player == p))
        refs.append(_norm(emb[idx[:n_ref]].mean(0)))
        rest.append(idx[n_ref:])
    C = np.array(refs)
    res = {}
    for q in sizes:
        sc, top1 = [], []
        for i, idx in enumerate(rest):
            if len(idx) < q:
                continue
            qe = _norm(emb[rng.choice(idx, q, replace=False)].mean(0))
            s = C @ qe
            r = int((s > s[i]).sum())
            sc.append(DECAY[r] if r < 5 else 0.0)
            top1.append(r == 0)
        res['ref%d_q%d' % (n_ref, q)] = (round(float(np.mean(sc)), 4), round(float(np.mean(top1)), 4))
    return res


class PidEval:
    def __init__(self, n_players=200):
        with np.load(os.path.join(DATA, 'pid_pub_cand.npz'), allow_pickle=True) as d:
            self.a = {k: d[k] for k in d.files if k != 'ids'}
        self.games = np.flatnonzero(self.a['player'] < n_players)
        self.player = self.a['player'][self.games]

    def evaluate(self, model, dev):
        t0 = time.time()
        emb = game_embeddings(model, dev, self.a, self.games)
        res = ident_scores(emb, self.player, 80, (1, 5, 10))
        res.update(ident_scores(emb, self.player, 10, (1, 3, 5)))
        res['mean'] = round(float(np.mean([v[0] for v in res.values()])), 4)
        res['eval_s'] = round(time.time() - t0, 1)
        return res


# ---------------------------------------------------------------- main
def main():
    global log
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='st1')
    ap.add_argument('--stop-at', default='')
    ap.add_argument('--max-minutes', type=float, default=0)
    ap.add_argument('--budget-hours', type=float, default=8.0)
    ap.add_argument('--channels', type=int, default=128)
    ap.add_argument('--blocks', type=int, default=10)
    ap.add_argument('--dim', type=int, default=128)
    ap.add_argument('--games', type=int, default=64, help='games (= players) per batch')
    ap.add_argument('--moves', type=int, default=16, help='moves per game')
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--margin', type=float, default=0.25)
    ap.add_argument('--scale', type=float, default=30.0)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--val-min', type=float, default=40)
    ap.add_argument('--val-players', type=int, default=200)
    ap.add_argument('--init', default='', help='se run whose best.pt initialises the trunk')
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--smoke', type=int, default=0, help='testing: stop after this many steps and validate')
    ap.add_argument('--per-player', type=int, default=1, help='games per player in a batch (>= 2 for --supcon)')
    ap.add_argument('--supcon', type=float, default=0.0, help='weight of the supervised contrastive loss')
    ap.add_argument('--tau', type=float, default=0.1)
    ap.add_argument('--sym', action='store_true', help='random board symmetry per training game')
    ap.add_argument('--init-from', default='', help='new run: start model and head from se_runs/<style run>/best.pt')
    ap.add_argument('--warmup', type=int, default=1000)
    a = ap.parse_args()
    run_dir = os.path.join(HERE, 'se_runs', a.run)
    os.makedirs(run_dir, exist_ok=True)
    log = Logger(os.path.join(HERE, 'logs', 'style_train_%s.log' % a.run))
    keep_awake()
    stop = None
    if a.stop_at:
        h, m = map(int, a.stop_at.split(':'))
        now = dt.datetime.now()
        stop = now.replace(hour=h, minute=m, second=0, microsecond=0)
        if stop <= now:
            stop += dt.timedelta(days=1)
    if a.max_minutes:
        lim = dt.datetime.now() + dt.timedelta(minutes=a.max_minutes)
        stop = min(stop, lim) if stop else lim
    dev = torch.device('cuda' if torch.cuda.is_available() and not a.cpu else 'cpu')
    torch.backends.cudnn.benchmark = True
    n_players = int(np.load(os.path.join(DATA, 'train', 'player.npy'), mmap_mode='r').max()) + 1
    ck = os.path.join(run_dir, 'last.pt')
    state = torch.load(ck, map_location='cpu', weights_only=False) if os.path.exists(ck) else None
    src = None
    if not state and a.init_from:
        src = torch.load(os.path.join(HERE, 'se_runs', a.init_from, 'best.pt'), map_location='cpu', weights_only=False)
    cfg = state['config'] if state else (src['config'] if src else dict(channels=a.channels, blocks=a.blocks, dim=a.dim))
    model = StyleNet(**cfg).to(dev).to(memory_format=torch.channels_last)
    head = CosFace(cfg['dim'], n_players, a.scale, a.margin).to(dev)
    params = list(model.parameters()) + list(head.parameters())
    decay = [p_ for p_ in model.parameters() if p_.ndim > 1]
    no_decay = [p_ for p_ in model.parameters() if p_.ndim <= 1]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=a.wd), dict(params=no_decay, weight_decay=0.0),
                             dict(params=list(head.parameters()), weight_decay=0.0)], lr=a.lr)
    step, train_s, session, best = 0, 0.0, 0, -1.0
    if state:
        model.load_state_dict(state['model'])
        head.load_state_dict(state['head'])
        try:
            opt.load_state_dict(state['opt'])
        except ValueError as ex:                      # checkpoint from the single-group optimiser of older runs
            log('optimiser state not restored (%s)' % ex)
        step, train_s, session, best = state['step'], state['train_s'], state['session'] + 1, state.get('best', -1.0)
    elif src:
        model.load_state_dict(src['model'])
        head.load_state_dict(src['head'])
        log('model and head initialised from %s/best.pt (step %d, val mean %s)' % (
            a.init_from, src['step'], src.get('val', {}).get('mean')))
    elif a.init:
        se = torch.load(os.path.join(HERE, 'se_runs', a.init, 'best.pt'), map_location='cpu', weights_only=False)['model']
        own = model.state_dict()
        moved = {k: v for k, v in se.items() if k in own and own[k].shape == v.shape and k.split('.')[0] in ('inp', 'bn', 'trunk')}
        own.update(moved)
        model.load_state_dict(own)
        log('trunk initialised from %s (%d tensors)' % (a.init, len(moved)))
    budget = a.budget_hours * 3600
    log('===== style train run %s session %d: %s, %d players, step %d, %.2f h of %.1f h, stop at %s =====' % (
        a.run, session, cfg, n_players, step, train_s / 3600, a.budget_hours, stop))
    log('games %d (per player %d), moves %d, lr %g, wd %g, supcon %g (tau %g), sym %s, warmup %d' % (
        a.games, a.per_player, a.moves, a.lr, a.wd, a.supcon, a.tau, a.sym, a.warmup))
    ev = PidEval(a.val_players)
    log('validation: %d candidate games of %d players' % (len(ev.games), a.val_players))
    loader = torch.utils.data.DataLoader(StyleStream(a.games, a.moves, 2000 + session + (300 if a.init_from else 0),
                                                     a.per_player, a.sym), batch_size=None,
                                         num_workers=a.workers, pin_memory=dev.type == 'cuda',
                                         persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers else None)

    def save(tag, extra=None):
        st = dict(model=model.state_dict(), head=head.state_dict(), opt=opt.state_dict(), step=step, train_s=train_s,
                  session=session, config=cfg, best=best, args=vars(a), time=time.strftime('%Y-%m-%d %H:%M:%S'))
        if extra:
            st.update(extra)
        tmp = os.path.join(run_dir, tag + '.tmp')
        torch.save(st, tmp)
        os.replace(tmp, os.path.join(run_dir, tag + '.pt'))

    def validate():
        nonlocal best
        r = ev.evaluate(model, dev)
        r.update(step=step, train_h=round(train_s / 3600, 3))
        log('VAL %s' % json.dumps(r))
        with open(os.path.join(run_dir, 'val_history.jsonl'), 'a', encoding='utf-8') as f:
            f.write(json.dumps(r) + '\n')
        if r['mean'] > best:
            best = r['mean']
            save('best', dict(val=r))
            log('new best %.4f -> best.pt' % best)

    t_last = t_val = t_rate = time.time()
    n_rate, agg_n, agg_loss, agg_acc, agg_sc = 0, 0, 0.0, 0.0, 0.0
    done = False
    G, M = a.games, a.moves
    for planes, scal, act, y in loader:
        planes, scal = planes.to(dev, non_blocking=True), scal.to(dev, non_blocking=True)
        act, y = act.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
        now = time.time()
        train_s += now - t_last
        t_last = now
        frac = min(1.0, train_s / budget)
        lr = a.lr * min(1.0, (step + 1) / a.warmup) * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * frac)))
        for gp in opt.param_groups:
            gp['lr'] = lr
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
            em = model(planes, scal, act)
        ge = em.float().view(G, M, -1).mean(1)
        logits = head(ge, y)
        loss = F.cross_entropy(logits, y)
        loss_sc = supcon_loss(ge, y, a.tau) if a.supcon > 0 else None
        if loss_sc is not None:
            loss = loss + a.supcon * loss_sc
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0)
        opt.step()
        step += 1
        n_rate += G * M
        if step % 20 == 0:
            agg_n += 1
            agg_loss += float(loss)
            agg_acc += float((head(ge.detach()).argmax(1) == y).float().mean())
            agg_sc += float(loss_sc) if loss_sc is not None else 0.0
        if step % 500 == 0:
            log('step %d | %.0f samples/s | loss %.3f (supcon %.3f) | game acc %.3f | lr %.2e | %.2f h' % (
                step, n_rate / (time.time() - t_rate), agg_loss / max(1, agg_n), agg_sc / max(1, agg_n),
                agg_acc / max(1, agg_n), lr, train_s / 3600))
            agg_n, agg_loss, agg_acc, agg_sc = 0, 0.0, 0.0, 0.0
            t_rate, n_rate = time.time(), 0
            save('last')
        if frac >= 1.0 or (a.smoke and step >= a.smoke):
            done = True
        if done or (stop and dt.datetime.now() >= stop):
            break
        if time.time() - t_val > a.val_min * 60:
            validate()
            t_val = t_last = time.time()
    save('last')
    validate()
    save('last')
    log('session end: step %d, %.2f h trained%s' % (step, train_s / 3600, ' (budget finished)' if done else ''))
    os._exit(0)


if __name__ == '__main__':
    main()
