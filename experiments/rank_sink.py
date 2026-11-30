"""Soft correction of the rank-level probabilities towards balanced level counts (CPU).

    <env python> tools/rank_sink.py --tag _se2r8b3o
The training data has the same number of games per level, and the predicted level counts of the test questions
are uneven (e.g. 100 'C' vs 60 '6D' of 800), so the test pools are probably balanced (40 questions per level).
CV: the out-of-fold blended probabilities of rank_kg_model.py (outputs/kg/oof<tag>.npz); a batch = 400 random
players with one pseudo-question each (like a test pool); Sinkhorn on the probabilities (rows to 1, columns to
n / 10 each, probabilities raised to 1 / tau first), then expected-score decoding.  Compared with no correction and
with the hard balanced assignment.  The best variant is applied to each test pool (400 questions) ->
outputs/kg/submission_rank_kg<tag>_sink.csv
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'tools'))
from aicup_common import Logger  # noqa: E402
from rank_kg_model import LEVELS, balanced_decode, expected_score_decode, score  # noqa: E402

OUT = os.path.join(HERE, 'outputs', 'kg')
log = Logger(os.path.join(HERE, 'logs', 'rank_sink.log'))


def sink(P, tau=1.0, n=3, col=None):
    L = np.log(np.clip(P, 1e-9, 1.0)) / tau
    col = np.full(P.shape[1], P.shape[0] / P.shape[1]) if col is None else col
    for _ in range(n):
        L = L - np.logaddexp.reduce(L, axis=1, keepdims=True)
        L = L - np.logaddexp.reduce(L, axis=0, keepdims=True) + np.log(col)[None, :]
    L = L - np.logaddexp.reduce(L, axis=1, keepdims=True)
    return np.exp(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', default='_se2r8b3o')
    ap.add_argument('--batches', type=int, default=300)
    a = ap.parse_args()
    with np.load(os.path.join(OUT, 'oof%s.npz' % a.tag), allow_pickle=True) as f:
        P, y, grp = f['nest_p'], f['y'], f['grp']
    players = np.unique(grp)
    lv_of = {p: y[grp == p][0] for p in players}
    log('===== %s: %d pseudo-questions of %d players; players per level %s =====' % (
        a.tag, len(y), len(players), np.bincount([lv_of[p] for p in players], minlength=10).tolist()))
    by = {p: np.flatnonzero(grp == p) for p in players}
    rng = np.random.default_rng(0)
    variants = {'plain': None, 'hard_bal': 'hard'}
    for tau in (0.7, 1.0, 1.5):
        for n in (1, 3, 10):
            variants['sink_t%.1f_n%d' % (tau, n)] = (tau, n)
    res = {k: [] for k in variants}
    for b in range(a.batches):
        ps = rng.choice(players, 400, replace=False)
        idx = np.array([rng.choice(by[p]) for p in ps])
        Pb, yb = P[idx], y[idx]
        for k, v in variants.items():
            if v is None:
                pred = expected_score_decode(Pb)
            elif v == 'hard':
                pred = balanced_decode(Pb, np.full(10, 40))
            else:
                pred = expected_score_decode(sink(Pb, *v))
            res[k].append(score(pred, yb))
    base = np.array(res['plain'])
    summary = {k: (round(float(np.mean(v)), 4), round(float(np.mean(np.array(v) - base)), 4),
                   round(float(np.std(np.array(v) - base) / np.sqrt(len(v))), 4)) for k, v in res.items()}
    log('score, gain vs plain, s.e. of the gain: %s' % json.dumps(dict(sorted(summary.items(), key=lambda kv: -kv[1][0]))))
    best = max((k for k in variants if k.startswith('sink')), key=lambda k: summary[k][0])
    # test pools
    pb = np.load(os.path.join(OUT, 'test_blend%s.npy' % a.tag))
    with open(os.path.join(OUT, 'test_ids%s.json' % a.tag), encoding='utf-8') as f:
        ids = json.load(f)
    pred_plain = expected_score_decode(pb)
    pred = np.empty(len(ids), int)
    for pool in ('pub', 'priv'):
        m = np.array([i.startswith(pool) for i in ids])
        pred[m] = expected_score_decode(sink(pb[m], *variants[best]))
    sub = pd.DataFrame({'question_id': ids, 'pred_rank': [LEVELS[k] for k in pred]})
    path = os.path.join(OUT, 'submission_rank_kg%s_sink.csv' % a.tag)
    sub.to_csv(path, index=False)
    log('best %s: test predictions changed %.3f; level counts plain %s -> corrected %s; written %s' % (
        best, float(np.mean(pred != pred_plain)), np.bincount(pred_plain, minlength=10).tolist(),
        np.bincount(pred, minlength=10).tolist(), path))
    sub_p = pd.DataFrame({'question_id': ids, 'pred_rank': [LEVELS[k] for k in pred_plain]})
    sub_p.to_csv(os.path.join(OUT, 'submission_rank_kg%s_plainre.csv' % a.tag), index=False)


if __name__ == '__main__':
    main()
