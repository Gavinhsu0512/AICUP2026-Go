"""Is test2 one question per candidate?  Collision rate of confident top-1 answers, real vs simulated (CPU).

    <env python> tools/pid_t2_struct.py   -> logs/pid_t2_struct.log
For the real test2 pools (raw-token fingerprint scores, outputs/pid/fp_scores_raw_<g>.npz) and for a simulated
injective pool (calibration players: 400 queries of 1/2/3/5 games from 400 different candidates, 10 references per
candidate), take the queries whose best candidate stands out most (z-gap) and count how many share their best
candidate with another of them.  An injective pool keeps the collisions to wrong answers only; several questions per
candidate would raise them.
"""
import collections
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'tools'))
from aicup_common import Logger  # noqa: E402
from pid_fp import Index  # noqa: E402
from pid_fp_raw import FINAL_ALPHA, FINAL_W, all_tokens  # noqa: E402

log = Logger(os.path.join(HERE, 'logs', 'pid_t2_struct.log'))


def collisions(S, fracs=(0.1, 0.2, 0.3, 0.5)):
    S = np.asarray(S, float)
    z = (S - S.mean(1, keepdims=True)) / np.maximum(S.std(1, keepdims=True), 1e-9)
    o = np.sort(z, 1)
    gap = o[:, -1] - o[:, -2]
    top = z.argmax(1)
    out = {}
    for f in fracs:
        k = max(2, int(len(S) * f))
        sel = np.argsort(-gap)[:k]
        c = collections.Counter(top[sel])
        out[f] = round(float(np.mean([c[t] > 1 for t in top[sel]])), 4)
    return out


def combined(g, w=0.4, style='style_st1_best'):
    from pid_combine import WHITEN, fit_whitener, unit, z
    with np.load(os.path.join('se_feats', style + '.npz')) as f:
        st = {k: f[k] for k in f.files}
    keys = [k for k in st if k.endswith(('_cand', '_query')) and not k.startswith('calib')]
    tf = fit_whitener(np.concatenate([st[k] for k in keys]).astype(np.float32), 128, WHITEN['half'])
    with np.load(os.path.join('outputs', 'pid', 'fp_scores_raw_%s.npz' % g), allow_pickle=True) as f:
        S = f['S']
    ce, cp = tf(st['%s_cand' % g].astype(np.float32)), st['%s_cand_player' % g]
    cent = np.array([unit(ce[cp == i].mean(0)) for i in range(S.shape[1])])
    qe, qq = tf(st['%s_query' % g].astype(np.float32)), st['%s_query_question' % g]
    Q = np.array([unit(qe[qq == i].mean(0)) for i in range(S.shape[0])])
    return w * z(S) + (1 - w) * z(Q @ cent.T)


def main():
    t0 = time.time()
    for g in ('pub', 'priv', 'pub2', 'priv2'):
        M = combined(g)
        log('real %s combined fp+style (%d x %d): share of confident queries whose best candidate is shared: %s' % (
            g, *M.shape, collisions(M)))
    for g in ('pub2', 'priv2'):
        with np.load(os.path.join('outputs', 'pid', 'fp_scores_raw_%s.npz' % g), allow_pickle=True) as f:
            S = f['S']
        log('real %s (%d x %d): share of confident queries whose best candidate is shared: %s' % (g, *S.shape, collisions(S)))
    with np.load('se_data/calibB.npz') as d:
        player = d['player']
    sgf = pd.read_pickle('se_data/calibB_sgf.pkl')
    toks = [all_tokens(s, 'B') for s in sgf['sgf_content'].values]
    by = collections.defaultdict(list)
    for i, p in enumerate(player):
        by[int(p)].append(i)
    cands = sorted(p for p, v in by.items() if len(v) >= 15)
    for seed in range(3):
        rng = np.random.default_rng(seed)
        refs = {p: rng.choice(by[p], 10, replace=False) for p in cands}
        rest = {p: np.setdiff1d(by[p], refs[p]) for p in cands}
        index = Index([toks[i] for p in cands for i in refs[p]], [p for p in cands for _ in range(10)])
        for mode in ('injective', 'with_repeats'):
            if mode == 'injective':
                qp = rng.choice(cands, 400, replace=False)
            else:                                # 400 questions drawn from 250 candidates (several per candidate)
                qp = rng.choice(rng.choice(cands, 250, replace=False), 400, replace=True)
            qs = rng.permutation(np.repeat((1, 2, 3, 5), 100))
            S = np.array([index.score([toks[i] for i in rng.choice(rest[p], s, replace=False)], FINAL_W, FINAL_ALPHA)
                          for p, s in zip(qp, qs)])
            log('sim seed %d %s (%d x %d): %s (%.0f s)' % (seed, mode, *S.shape, collisions(S), time.time() - t0))


if __name__ == '__main__':
    main()
