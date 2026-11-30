"""How much does the style embedding know about the level?  Quick probe on the calibration players (CPU).

    <env python> tools/rank_style_probe.py [--style style_st4_best]
Uses the embeddings of the calibration players' black games (key calibB, levels calibB_level) that style_infer.py
wrote.  Pseudo-questions of 5 / 10 random games per player (8 draws each), feature = mean embedding (half-whitened),
multinomial logistic regression, 5-fold group CV by player, expected-score decoding, competition score.
For comparison, the full rank model (KataGo + SE features) scores 0.629 / 0.676 at 5 / 10 games.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'tools'))
from aicup_common import Logger  # noqa: E402
from rank_kg_model import expected_score_decode, score  # noqa: E402

log = Logger(os.path.join(HERE, 'logs', 'rank_style_probe.log'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--style', default='style_st4_best')
    a = ap.parse_args()
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from pid_combine import fit_whitener
    with np.load(os.path.join(HERE, 'se_feats', a.style + '.npz')) as f:
        E, P, L = f['calibB'].astype(np.float32), f['calibB_player'], f['calibB_level']
    keys_fit = E
    tf = fit_whitener(keys_fit, 128, 0.25)
    E = tf(E)
    rng = np.random.default_rng(0)
    X, y, grp, size = [], [], [], []
    for p in np.unique(P):
        idx = np.flatnonzero(P == p)
        for n in (5, 10):
            if len(idx) < n:
                continue
            for _ in range(8):
                pick = rng.choice(idx, n, replace=False)
                X.append(E[pick].mean(0))
                y.append(int(L[idx[0]]))
                grp.append(int(p))
                size.append(n)
    X, y, grp, size = np.array(X), np.array(y), np.array(grp), np.array(size)
    log('%s: %d pseudo-questions of %d players, levels %s' % (a.style, len(y), len(set(grp)), np.bincount(y).tolist()))
    oof = np.zeros((len(y), 10))
    for tr, te in GroupKFold(5).split(X, y, grp):
        m = LogisticRegression(C=1.0, max_iter=2000)
        m.fit(X[tr], y[tr])
        pr = np.zeros((len(te), 10))
        pr[:, m.classes_] = m.predict_proba(X[te])
        oof[te] = pr
    pred = expected_score_decode(oof)
    res = {'all': round(score(pred, y), 4)}
    for n in (5, 10):
        m_ = size == n
        res['n%d' % n] = round(score(pred[m_], y[m_]), 4)
    res['exact'] = round(float(np.mean(oof.argmax(1) == y)), 4)
    log('logistic probe on the mean style embedding: %s' % json.dumps(res))


if __name__ == '__main__':
    main()
