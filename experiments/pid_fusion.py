"""Learned fusion of the player-identification scores (CPU).

    <env python> tools/pid_fusion.py --styles style_st1_best,style_st2_best,style_st3_best [--fit-all]
On the labelled public candidate pool, test2-like queries (10 reference games per candidate, queries of 1/2/3/5 other
games, one per candidate and size) are scored by the raw+raw2 fingerprints and by every style model (half-whitened,
fitted on the other pools).  Each score matrix is z-scored per query.  A conditional-logit model (softmax over the
candidates of a query; features = the z-scores and their products with log(query size)) is fitted on one split of
reference games and evaluated on the other, against the fixed mix used so far (0.4 fingerprints + 0.6 mean style).
--fit-all also fits on both splits together and writes the weights to outputs/pid/fusion_weights.json.
"""
import argparse
import collections
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'tools'))
from aicup_common import Logger  # noqa: E402
from pid_combine import FP_ALPHA_RAW2, FP_W_RAW2, WHITEN, fit_whitener, unit, z  # noqa: E402
from pid_fp import Index, comp_rank_score  # noqa: E402
from pid_fp_raw import all2_tokens  # noqa: E402

log = Logger(os.path.join(HERE, 'logs', 'pid_fusion.log'))
SIZES = (1, 2, 3, 5)
OTHER = ('priv_cand', 'pub2_cand', 'priv2_cand', 'priv_query', 'pub2_query', 'priv2_query')


def build(toks, embs, by, seed, n_ref=10):
    """-> list over sizes of (X (n_q, n_c, n_feat_base), truth, size)."""
    rng = np.random.default_rng(seed)
    ref_t, ref_p, rest, refs = [], [], {}, {}
    for p, idx in by.items():
        idx = list(rng.permutation(idx))
        ref_t += [toks[i] for i in idx[:n_ref]]
        ref_p += [p] * n_ref
        refs[p] = idx[:n_ref]
        rest[p] = idx[n_ref:]
    index = Index(ref_t, ref_p)
    cents = []
    for emb in embs:
        cent = np.zeros((len(index.players), emb.shape[1]))
        for p in index.players:
            cent[index.pidx[p]] = unit(emb[refs[p]].mean(0))
        cents.append(cent)
    out = []
    for q in SIZES:
        F, S, truth = [], [[] for _ in embs], []
        for p, idx in rest.items():
            pick = rng.choice(idx, q, replace=False)
            F.append(index.score([toks[i] for i in pick], FP_W_RAW2, FP_ALPHA_RAW2))
            for j, (emb, cent) in enumerate(zip(embs, cents)):
                S[j].append(cent @ unit(emb[pick].mean(0)))
            truth.append(index.pidx[p])
        X = np.stack([z(F)] + [z(s) for s in S], -1)          # (n_q, n_c, 1 + n_styles)
        out.append((X, np.array(truth), q))
    return out


def features(X, q):
    lq = np.log(q)
    return np.concatenate([X, X * lq], -1)


def nll(w, data, l2):
    tot, n = 0.0, 0
    grad = np.zeros_like(w)
    for X, t, q in data:
        Fx = features(X, q)                      # (n_q, n_c, d)
        s = Fx @ w
        s = s - s.max(1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(1, keepdims=True)
        idx = np.arange(len(t))
        tot -= np.log(p[idx, t] + 1e-12).sum()
        grad -= (Fx[idx, t] - (p[..., None] * Fx).sum(1)).sum(0)
        n += len(t)
    return tot / n + l2 * (w ** 2).sum(), grad / n + 2 * l2 * w


def score(data, w=None, fixed=None):
    res = {}
    for X, t, q in data:
        if fixed is not None:
            M = fixed[0] * X[..., 0] + fixed[1] * X[..., 1:].mean(-1)
        else:
            M = features(X, q) @ w
        res[q] = float(np.mean([comp_rank_score(M[i], tt)[0] for i, tt in enumerate(t)]))
    res['avg'] = float(np.mean([res[q] for q in SIZES]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--styles', required=True)
    ap.add_argument('--fit-all', action='store_true')
    ap.add_argument('--l2', type=float, default=1e-3)
    a = ap.parse_args()
    t0 = time.time()
    d = pd.read_csv('tests/player_identification_candidates_public.csv')
    toks = [all2_tokens(s, c) for s, c in zip(d['sgf_content'].values, d['color'].values)]
    by = collections.defaultdict(list)
    for i, p in enumerate(d['player_id'].values):
        by[p].append(i)
    embs = []
    names = a.styles.split(',')
    for name in names:
        with np.load(os.path.join('se_feats', name + '.npz')) as f:
            other = np.concatenate([f[k] for k in OTHER]).astype(np.float32)
            embs.append(fit_whitener(other, 128, WHITEN['half'])(f['pub_cand'].astype(np.float32)))
    log('===== fusion: styles %s (%.0f s) =====' % (names, time.time() - t0))
    splits = [build(toks, embs, by, seed) for seed in (0, 1)]
    log('splits built (%.0f s)' % (time.time() - t0))
    dim = 2 * (1 + len(embs))
    for tr, te in ((0, 1), (1, 0)):
        w0 = np.zeros(dim)
        w0[0] = 0.4 * 5
        w0[1:1 + len(embs)] = 0.6 * 5 / len(embs)
        r = minimize(nll, w0, args=(splits[tr], a.l2), jac=True, method='L-BFGS-B')
        fx = score(splits[te], fixed=(0.4, 0.6))
        lw = score(splits[te], w=r.x)
        log('fit on split %d, test on %d: fixed %s | learned %s | w %s' % (
            tr, te, json.dumps({k: round(v, 4) for k, v in fx.items()}), json.dumps({k: round(v, 4) for k, v in lw.items()}),
            np.round(r.x, 3).tolist()))
    if a.fit_all:
        w0 = np.zeros(dim)
        w0[0] = 2.0
        w0[1:1 + len(embs)] = 3.0 / len(embs)
        r = minimize(nll, w0, args=(splits[0] + splits[1], a.l2), jac=True, method='L-BFGS-B')
        out = {'styles': names, 'w': r.x.tolist(), 'features': 'z-scores [fp, styles...] and the same times log(size)'}
        os.makedirs(os.path.join('outputs', 'pid'), exist_ok=True)
        json.dump(out, open(os.path.join('outputs', 'pid', 'fusion_weights.json'), 'w'), indent=1)
        log('fitted on both splits: w %s -> outputs/pid/fusion_weights.json' % np.round(r.x, 3).tolist())
    log('done (%.0f s)' % (time.time() - t0))


if __name__ == '__main__':
    main()
