"""Test-time adaptation of a style network on the labelled candidate games of the player-identification pools (GPU).

    <env python> tools/style_tta.py --run st1 --mode eval --seed 0 [--minutes 12]
    <env python> tools/style_tta.py --run st1 --mode predict [--minutes 20]
The candidate files give reference games with their candidate ids: they are the gallery the questions are matched
against.  The trained network is fine-tuned with a CosFace head over those candidates (one class per candidate of
every pool), so its embedding separates exactly these players better.
  eval:    the public test pool plays the part of a test2 pool: of its candidates only the 10 reference games of the
           pid_combine.py --eval ref-10 split (same seed) are trained on, plus all candidate games of the other
           three pools; then all public candidate games are embedded -> se_feats/style_<run>_tta<seed>.npz
           (key pub_cand), scored by pid_combine.py --eval --style style_<run>_tta<seed> --whiten self --seed <seed>.
  t2eval:  the test2 setting (mixed colours): the pid_t2eval.py split of pub2 and priv2 (3 held-out games per
           candidate) is respected -- the held-out games are never trained on; all other candidate games of the four
           pools are.  All pub2 / priv2 candidate games are embedded -> se_feats/style_<run>_t2tta<seed>.npz, scored by
           pid_t2eval.py --styles style_<run>_t2tta<seed> --seeds <seed> --t2fit (baseline: the same with style_<run>_best).
  predict: all candidate games of the four pools are trained on; candidates and questions of every pool are
           embedded -> se_feats/style_<run>_tta.npz (same keys as style_infer.py).
The classification head starts from the normalised mean embedding of each candidate's training games.
"""
import argparse
import collections
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'tools'))
from aicup_common import Logger, keep_awake  # noqa: E402
from se_data import NN, NPLANES, NSCAL, samples_at  # noqa: E402
from se_model import CosFace, StyleNet  # noqa: E402
from style_train import DATA, game_embeddings, pick_moves  # noqa: E402

log = Logger(os.path.join(HERE, 'logs', 'style_tta.log'))
POOLS = ('pub', 'priv', 'pub2', 'priv2')
CSV = {'pub': 'candidates_public', 'priv': 'candidates_private', 'pub2': 'candidates2_public',
       'priv2': 'candidates2_private'}


def eval_refs(seed, n_ref=10):
    """Row indices of the public candidate games used as references by pid_combine.evaluate (ref-10 split)."""
    d = pd.read_csv('tests/player_identification_candidates_public.csv', usecols=['player_id'])
    by = collections.defaultdict(list)
    for i, p in enumerate(d['player_id'].values):
        by[p].append(i)
    rng = np.random.default_rng(seed)
    keep = []
    for p, idx in by.items():
        idx = list(rng.permutation(idx))
        keep += idx[:n_ref]
    return np.array(sorted(keep))


class Batches:
    """Random batches of G games (a random class, then one of its training games), M player moves each."""

    def __init__(self, arrs, items, labels, G, M, seed):
        self.arrs, self.items, self.labels, self.G, self.M = arrs, items, labels, G, M
        self.rng = np.random.default_rng(seed)
        self.by = collections.defaultdict(list)
        for k, c in enumerate(labels):
            self.by[int(c)].append(k)
        self.classes = np.array(sorted(self.by))

    def next(self):
        G, M = self.G, self.M
        planes = np.zeros((G * M, NPLANES, NN), np.uint8)
        scal = np.zeros((G * M, NSCAL), np.float32)
        act = np.zeros(G * M, np.int64)
        y = np.zeros(G, np.int64)
        k = 0
        for gi in range(G):
            while True:
                c = int(self.rng.choice(self.classes))
                pool, g = self.items[self.rng.choice(self.by[c])]
                a = self.arrs[pool]
                s, e = int(a['offsets'][g]), int(a['offsets'][g + 1])
                col = a['colors'][s:e]
                side = np.flatnonzero(col == a['who'][g])
                if len(side):
                    break
            ts = pick_moves(side, self.rng, M)
            uniq, cnt = np.unique(ts, return_counts=True)
            k0 = k
            k = samples_at(a['moves'][s:e], col, int(a['hd'][g]), uniq, planes, scal, act, start=k)
            if (cnt > 1).any():
                reps = np.repeat(np.arange(k0, k), cnt)
                planes[k0:k0 + M] = planes[reps].copy()
                scal[k0:k0 + M] = scal[reps].copy()
                act[k0:k0 + M] = act[reps].copy()
            k = k0 + M
            y[gi] = c
        return torch.from_numpy(planes), torch.from_numpy(scal), torch.from_numpy(act), torch.from_numpy(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='st1')
    ap.add_argument('--ckpt', default='best')
    ap.add_argument('--mode', default='eval', choices=['eval', 't2eval', 'predict'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--minutes', type=float, default=12)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--head-lr', type=float, default=2e-3)
    ap.add_argument('--games', type=int, default=64)
    ap.add_argument('--moves', type=int, default=16)
    ap.add_argument('--tag', default='tta')
    ap.add_argument('--bs', type=int, default=4096)
    ap.add_argument('--smoke', action='store_true', help='testing: 2 games per class for the head, few embeddings')
    ap.add_argument('--freeze-trunk', action='store_true', help='only the embedding MLP (and the head) is adapted; '
                    'the trunk stays fixed in eval mode')
    a = ap.parse_args()
    keep_awake()
    t0 = time.time()
    dev = torch.device('cuda')
    st = torch.load(os.path.join(HERE, 'se_runs', a.run, a.ckpt + '.pt'), map_location='cpu', weights_only=False)
    model = StyleNet(**st['config']).to(dev).to(memory_format=torch.channels_last)
    model.load_state_dict(st['model'])
    arrs = {}
    for g in POOLS:
        with np.load(os.path.join(DATA, 'pid_%s_cand.npz' % g), allow_pickle=True) as f:
            arrs[g] = {k: f[k] for k in f.files if k != 'ids'}
    # training games and classes
    items, labels, base = [], [], 0
    for g in POOLS:
        rows = np.arange(len(arrs[g]['who']))
        if a.mode == 'eval' and g == 'pub':
            rows = eval_refs(a.seed)
        if a.mode == 't2eval' and g in ('pub2', 'priv2'):
            from pid_t2eval import split
            refs, _held, _qc = split(arrs[g]['player'], a.seed)
            rows = np.array(sorted(i for p in refs for i in refs[p]))
        pl = arrs[g]['player']
        for r in rows:
            items.append((g, int(r)))
            labels.append(base + int(pl[r]))
        base += int(pl.max()) + 1
    labels = np.array(labels)
    n_cls = base
    log('===== style TTA %s/%s mode %s seed %d: %d training games, %d candidate classes, %.0f min, lr %g =====' % (
        a.run, a.ckpt, a.mode, a.seed, len(items), n_cls, a.minutes, a.lr))
    # head initialised from the class means (up to 10 games per class)
    rng = np.random.default_rng(a.seed + 7)
    by = collections.defaultdict(list)
    for k, c in enumerate(labels):
        by[int(c)].append(k)
    head = CosFace(st['config']['dim'], n_cls).to(dev)
    with torch.no_grad():
        W = np.zeros((n_cls, st['config']['dim']), np.float32)
        for g in POOLS:
            per = 2 if a.smoke else 10
            ks = [k for c in by for k in (rng.choice(by[c], min(per, len(by[c])), replace=False))
                  if items[k][0] == g]
            if not ks:
                continue
            emb = game_embeddings(model, dev, arrs[g], np.array([items[k][1] for k in ks]), bs=a.bs)
            np.add.at(W, labels[ks], emb)
        head.w.copy_(torch.from_numpy(W / np.maximum(np.linalg.norm(W, axis=1, keepdims=True), 1e-9)))
    log('head initialised from class means (%.0f s)' % (time.time() - t0))
    if a.freeze_trunk:
        for n_, p_ in model.named_parameters():
            p_.requires_grad = n_.startswith('mlp') or n_ == 'pass_vec'
    params = [p_ for p_ in model.parameters() if p_.requires_grad]
    log('adapting %d of %d parameter tensors' % (len(params), len(list(model.parameters()))))
    opt = torch.optim.AdamW([dict(params=params, lr=a.lr, weight_decay=0.01),
                             dict(params=head.parameters(), lr=a.head_lr, weight_decay=0.0)])
    batches = Batches(arrs, items, labels, a.games, a.moves, a.seed + 11)
    if a.freeze_trunk:
        model.eval()                 # batch norm keeps its running statistics; the MLP has no mode-dependent layers
    else:
        model.train()
    step, t_train, agg, accs = 0, time.time(), 0.0, 0.0
    while time.time() - t_train < a.minutes * 60:
        planes, scal, act, y = batches.next()
        planes, scal, act, y = planes.to(dev), scal.to(dev), act.to(dev), y.to(dev)
        frac = (time.time() - t_train) / (a.minutes * 60)
        for gi, grp in enumerate(opt.param_groups):
            base_lr = a.lr if gi == 0 else a.head_lr
            grp['lr'] = base_lr * min(1.0, (step + 1) / 100) * 0.5 * (1 + np.cos(np.pi * min(frac, 1.0)))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            em = model(planes, scal, act)
        ge = em.float().view(a.games, a.moves, -1).mean(1)
        loss = F.cross_entropy(head(ge, y), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(head.parameters()), 5.0)
        opt.step()
        step += 1
        agg += float(loss)
        accs += float((head(ge.detach()).argmax(1) == y).float().mean())
        if step % 200 == 0:
            log('step %d | loss %.3f | acc %.3f | %.1f min' % (step, agg / 200, accs / 200, (time.time() - t_train) / 60))
            agg, accs = 0.0, 0.0
    log('fine-tuned %d steps (%.0f s)' % (step, time.time() - t0))
    model.eval()
    os.makedirs(os.path.join(HERE, 'se_feats'), exist_ok=True)
    out = {}
    if a.mode == 't2eval':
        for g in ('pub2', 'priv2'):
            n_emb = 500 if a.smoke else len(arrs[g]['who'])
            out['%s_cand' % g] = game_embeddings(model, dev, arrs[g], np.arange(n_emb), bs=a.bs).astype(np.float16)
            out['%s_cand_player' % g] = arrs[g]['player'][:n_emb]
        path = os.path.join(HERE, 'se_feats', 'style_%s_t2%s%d%s.npz' % (a.run, a.tag, a.seed, '_smoke' if a.smoke else ''))
    elif a.mode == 'eval':
        n_emb = 500 if a.smoke else len(arrs['pub']['who'])
        out['pub_cand'] = game_embeddings(model, dev, arrs['pub'], np.arange(n_emb), bs=a.bs).astype(np.float16)
        out['pub_cand_player'] = arrs['pub']['player']
        path = os.path.join(HERE, 'se_feats', 'style_%s_%s%d%s.npz' % (a.run, a.tag, a.seed, '_smoke' if a.smoke else ''))
    else:
        for g in POOLS:
            out['%s_cand' % g] = game_embeddings(model, dev, arrs[g], np.arange(len(arrs[g]['who'])), bs=a.bs).astype(np.float16)
            out['%s_cand_player' % g] = arrs[g]['player']
            with np.load(os.path.join(DATA, 'pid_%s_query.npz' % g), allow_pickle=True) as f:
                qa = {k: f[k] for k in f.files if k != 'qids'}
            out['%s_query' % g] = game_embeddings(model, dev, qa, np.arange(len(qa['who'])), bs=a.bs).astype(np.float16)
            out['%s_query_question' % g] = qa['question']
            log('%s embedded (%.0f s)' % (g, time.time() - t0))
        path = os.path.join(HERE, 'se_feats', 'style_%s_%s.npz' % (a.run, a.tag))
    np.savez(path, **out)
    log('written %s (%.0f s)' % (path, time.time() - t0))


if __name__ == '__main__':
    main()
