"""Average the blended level probabilities of two rank models (CPU).

    <env python> tools/rank_ens.py --tags _se2r8b3o,_se3r8b3
CV: the out-of-fold blended probabilities saved by rank_kg_model.py (outputs/kg/oof<tag>.npz; same pseudo-questions
in every run) are averaged with weights 0..1 and decoded by expected score.  If the average beats the best single
model, the averaged test probabilities are written as outputs/kg/submission_rank_ens<w>.csv.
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
from rank_kg_model import LEVELS, expected_score_decode, score  # noqa: E402

OUT = os.path.join(HERE, 'outputs', 'kg')
log = Logger(os.path.join(HERE, 'logs', 'rank_ens.log'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tags', default='_se2r8b3o,_se3r8b3')
    a = ap.parse_args()
    tags = a.tags.split(',')
    P, Y, G = [], [], []
    for t in tags:
        with np.load(os.path.join(OUT, 'oof%s.npz' % t), allow_pickle=True) as f:
            P.append(f['nest_p'])
            Y.append(f['y'])
            G.append(f['grp'])
    assert all((y == Y[0]).all() for y in Y) and all((g == G[0]).all() for g in G), 'pseudo-questions differ'
    y = Y[0]
    res = {}
    for w in np.linspace(0, 1, 11):
        p = w * P[0] + (1 - w) * P[1]
        res['%.1f' % w] = round(score(expected_score_decode(p), y), 4)
    log('CV of w * %s + (1 - w) * %s: %s' % (tags[0], tags[1], json.dumps(res)))
    best_w = max(res, key=res.get)
    single = max(res['1.0'], res['0.0'])
    log('best w %s: %.4f vs best single %.4f (gain %.4f)' % (best_w, res[best_w], single, res[best_w] - single))
    if res[best_w] > single:
        w = float(best_w)
        T = [np.load(os.path.join(OUT, 'test_blend%s.npy' % t)) for t in tags]
        ids = [json.load(open(os.path.join(OUT, 'test_ids%s.json' % t), encoding='utf-8')) for t in tags]
        assert ids[0] == ids[1]
        pred = expected_score_decode(w * T[0] + (1 - w) * T[1])
        sub = pd.DataFrame({'question_id': ids[0], 'pred_rank': [LEVELS[k] for k in pred]})
        path = os.path.join(OUT, 'submission_rank_ens%.1f.csv' % w)
        sub.to_csv(path, index=False)
        single_pred = [expected_score_decode(t_) for t_ in T]
        log('written %s; changed vs %s: %.3f, vs %s: %.3f; level counts %s' % (
            path, tags[0], float(np.mean(pred != single_pred[0])), tags[1], float(np.mean(pred != single_pred[1])),
            np.bincount(pred, minlength=10).tolist()))


if __name__ == '__main__':
    main()
