"""Simulate the test2 player-identification setting on the calibration players (never trained on) and compare
scoring variants (CPU).

    <env python> tools/pid_sim.py --styles style_st1_best[,style_st2_best,...] [--seeds 3] [--fp raw|base|none]
Pool: the black games of the 800 calibration players (se_data/calibB.npz from calib_black_prep.py); candidates =
players with >= 15 such games (~560, test2 has 600); each candidate gets 10 random reference games; 400 of them get
one query of 1 / 2 / 3 / 5 other games (100 each), like the 400 test2 questions.  Scores: opening fingerprints
(pid_fp tokens, optionally + the raw tokens of pid_fp_raw.py), style embeddings (half-whitened, fitted on all pool
games), their z-scored mix, and post-processing (hubness correction / assignment).  -> logs/pid_sim.log
"""
import argparse
import collections
import json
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
from pid_combine import FP_ALPHA, FP_W, fit_lda, fit_whitener, labelled_pools, unit, z  # noqa: E402
from pid_fp import Index, assign_rank, comp_rank_score, tokens  # noqa: E402

log = Logger(os.path.join(HERE, 'logs', 'pid_sim.log'))
SIZES = (1, 2, 3, 5)


def score_of(M, truth):
    return float(np.mean([comp_rank_score(M[i], t)[0] for i, t in enumerate(truth)]))


def hub(M, k=10, beta=1.0):
    """CSLS-style hubness correction: subtract beta * (mean of each candidate's k best scores over the queries)."""
    k = min(k, M.shape[0])
    r = np.sort(M, 0)[-k:].mean(0)
    return M - beta * r[None, :]


def collisions(M, fracs=(0.1, 0.2, 0.3, 0.5)):
    """Share of the most confident queries (largest z-gap between best and second) whose best candidate is also the
    best candidate of another of them -- the statistic computed on the real test2 pools by pid_t2_struct.py."""
    Z = (M - M.mean(1, keepdims=True)) / np.maximum(M.std(1, keepdims=True), 1e-9)
    o = np.sort(Z, 1)
    gap = o[:, -1] - o[:, -2]
    top = Z.argmax(1)
    out = []
    for f in fracs:
        sel = np.argsort(-gap)[:max(2, int(len(M) * f))]
        c = collections.Counter(top[sel])
        out.append(float(np.mean([c[t] > 1 for t in top[sel]])))
    return out


def colz(M, beta=1.0):
    """Partial column standardisation (candidate-wise)."""
    return M - beta * M.mean(0, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--styles', default='')
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--fp', default='base', choices=['base', 'raw', 'raw2', 'none'])
    ap.add_argument('--raw-w', default='', help='json weights for --fp raw (default: pid_fp_raw FINAL values)')
    ap.add_argument('--repeats', type=int, default=0, help='draw the 400 questions from this many candidates '
                    '(with repeats); 0 = one question per candidate')
    ap.add_argument('--min-games', type=int, default=15)
    ap.add_argument('--whiten', default='half', choices=['half', 'lda', 'wccn'])
    ap.add_argument('--lda-dim', type=int, default=128)
    ap.add_argument('--lda-shrink', type=float, default=0.1)
    ap.add_argument('--n-ref', type=int, default=10)
    ap.add_argument('--n-q', type=int, default=400)
    a = ap.parse_args()
    t0 = time.time()
    with np.load('se_data/calibB.npz') as d:
        player = d['player']
    sgf = pd.read_pickle('se_data/calibB_sgf.pkl')
    assert len(sgf) == len(player)
    by = collections.defaultdict(list)
    for i, p in enumerate(player):
        by[int(p)].append(i)
    cands = sorted(p for p, v in by.items() if len(v) >= a.min_games)
    log('===== pid_sim: %d games, %d candidates (>= %d games), styles %s, fp %s, repeats %d =====' % (
        len(player), len(cands), a.min_games, a.styles, a.fp, a.repeats))
    toks, w_fp = None, None
    if a.fp != 'none':
        if a.fp == 'raw2':
            from pid_combine import FP_ALPHA_RAW2, FP_W_RAW2
            from pid_fp_raw import all2_tokens
            w_fp = json.loads(a.raw_w) if a.raw_w else dict(FP_W_RAW2)
            globals()['FP_ALPHA'] = FP_ALPHA_RAW2
            toks = [all2_tokens(s, 'B') for s in sgf['sgf_content'].values]
        elif a.fp == 'raw':
            from pid_fp_raw import FINAL_ALPHA, FINAL_W, all_tokens
            w_fp = json.loads(a.raw_w) if a.raw_w else dict(FINAL_W)
            globals()['FP_ALPHA'] = FINAL_ALPHA
            toks = [all_tokens(s, 'B') for s in sgf['sgf_content'].values]
        else:
            toks = [tokens(s, 'B') for s in sgf['sgf_content'].values]
            w_fp = dict(FP_W)
        if w_fp is None:
            raise SystemExit('--raw-w is required with --fp raw')
        log('tokenised (%.0f s)' % (time.time() - t0))
    styles = {}
    for name in [s for s in a.styles.split(',') if s]:
        with np.load(os.path.join('se_feats', name + '.npz')) as f:
            E = f['calibB'].astype(np.float32)
            assert (f['calibB_player'] == player).all()
        if a.whiten == 'half':
            styles[name] = fit_whitener(E, 128, 0.25)(E)
        else:                              # supervised projection fitted on the labelled test candidates
            with np.load(os.path.join('se_feats', name + '.npz')) as f:
                Et, yt = labelled_pools(f, ('pub', 'priv', 'pub2', 'priv2'))
            styles[name] = fit_lda(Et, yt, a.lda_dim, a.lda_shrink, a.whiten)(E)
    res = collections.defaultdict(list)
    coll = collections.defaultdict(list)
    for seed in range(a.seeds):
        rng = np.random.default_rng(100 + seed)
        refs = {p: rng.choice(by[p], a.n_ref, replace=False) for p in cands}
        rest = {p: np.setdiff1d(by[p], refs[p]) for p in cands}
        if a.repeats:
            qp = rng.choice(rng.choice(cands, a.repeats, replace=False), a.n_q, replace=True)
        else:
            qp = rng.choice(cands, a.n_q, replace=False)
        qs = np.repeat(SIZES, a.n_q // len(SIZES))
        rng.shuffle(qs)
        queries = [rng.choice(rest[p], s, replace=False) for p, s in zip(qp, qs)]
        cidx = {p: i for i, p in enumerate(cands)}
        truth = [cidx[p] for p in qp]
        mats = {}
        if toks is not None:
            index = Index([toks[i] for p in cands for i in refs[p]], [p for p in cands for _ in range(a.n_ref)])
            assert index.players == cands
            mats['fp'] = z([index.score([toks[i] for i in q], w_fp, FP_ALPHA) for q in queries])
        for name, E in styles.items():
            cent = np.array([unit(E[refs[p]].mean(0)) for p in cands])
            Q = np.array([unit(E[q].mean(0)) for q in queries])
            mats[name] = z(Q @ cent.T)
        if len(styles) > 1:
            mats['st_ens'] = z(np.mean([mats[n] for n in styles], 0))
        variants = {}
        for k, M in mats.items():
            variants[k] = M
        st_keys = [k for k in mats if k != 'fp']
        if 'fp' in mats:
            for sk in st_keys:
                for w in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
                    variants['%s+fp%.2f' % (sk, w)] = w * mats['fp'] + (1 - w) * mats[sk]
        for k, M in list(variants.items()):
            for beta in (0.3, 0.6, 1.0):
                variants['%s|hub%.1f' % (k, beta)] = hub(M, 10, beta)
            variants['%s|colz' % k] = colz(M, 1.0)
            variants['%s|assign' % k] = assign_rank(M)
        for k, M in variants.items():
            res[k].append([score_of(M[qs == s], [t for t, ss in zip(truth, qs) if ss == s]) for s in SIZES])
        for k in [k for k in variants if '|' not in k and ('fp0.40' in k or k == 'fp')]:
            coll[k].append(collisions(variants[k]))
        log('seed %d done (%.0f s)' % (seed, time.time() - t0))
    for k, v in coll.items():
        log('collisions (top 10/20/30/50%% confident) %-28s %s' % (k, np.round(np.mean(v, 0), 3).tolist()))
    rows = []
    for k, v in res.items():
        v = np.array(v).mean(0)
        rows.append((float(v.mean()), k, v))
    rows.sort(reverse=True)
    for m, k, v in rows:
        log('%-40s %.4f   q1 %.4f q2 %.4f q3 %.4f q5 %.4f' % (k, m, *v))
    log('done (%.0f s)' % (time.time() - t0))


if __name__ == '__main__':
    main()
