"""Rank prediction from the SE network alone (used while the KataGo test features are incomplete).

    <env python> tools/rank_se_model.py --se se1_best
Per game (se_feats/<name>.npz from se_infer.py): mean per-move log-likelihood of the 10 levels over the player's
moves and over the opponent's moves; HD[1] colour flags.  Per question: move-weighted means.  Logistic regression
and gradient boosting, player-grouped 5-fold CV on pseudo-questions of 5 / 10 / 15 games of the calibration
players; expected-score decoding.  Writes outputs/kg/submission_rank_se.csv and outputs/kg/rank_se_cv.json.
"""
import argparse
import json
import math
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
from rank_kg_model import LEVELS, expected_score_decode, score  # noqa: E402

OUT = os.path.join(HERE, 'outputs', 'kg')
log = Logger(os.path.join(HERE, 'logs', 'rank_se_model.log'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--se', default='se1_best')
    ap.add_argument('--reps', type=int, default=3)
    a = ap.parse_args()
    t0 = time.time()
    games = pd.read_csv('kg_feats/games.csv', dtype={'pid': str, 'qid': str})
    with np.load(os.path.join('se_data', 'calib.npz')) as d:
        cal_gid, cal_hd, cal_who = d['gid'], d['hd'], d['who']
    with np.load(os.path.join('se_data', 'test.npz')) as d:
        te_gid, te_hd, te_who = d['gid'], d['hd'], d['who']
    hd = dict(zip(np.concatenate([cal_gid, te_gid]).tolist(), np.concatenate([cal_hd, te_hd]).tolist()))
    who = dict(zip(np.concatenate([cal_gid, te_gid]).tolist(), np.concatenate([cal_who, te_who]).tolist()))
    with np.load(os.path.join('se_feats', a.se + '.npz')) as d:
        se = {k: d[k] for k in d.files}
    feats = {}
    for i, g in enumerate(se['gid'].tolist()):
        f = {'n_moves': float(se['n_player'][i])}
        mp = se['lp_player'][i] / max(1, se['n_player'][i])
        mo = se['lp_opp'][i] / max(1, se['n_opp'][i])
        for k in range(10):
            f['p%d' % k] = mp[k]
            f['o%d' % k] = mo[k]
        h, c = hd.get(g, 0), who.get(g, 0)
        f['hd1'] = float(h == 1)
        f['hd1_black'] = float(h == 1 and c == 0)
        f['hd1_white'] = float(h == 1 and c == 1)
        feats[g] = f

    def qfeat(gids):
        d = pd.DataFrame([feats[x] for x in gids])
        w = d['n_moves'].clip(lower=1).values
        out = {c: float(np.average(d[c].values, weights=w)) for c in d.columns}
        out['n_games'] = len(gids)
        pv = np.array([out['p%d' % k] for k in range(10)])
        ov = np.array([out['o%d' % k] for k in range(10)])
        out['p_argmax'] = float(pv.argmax())
        out['o_argmax'] = float(ov.argmax())
        out['po_argmax'] = float((pv + ov).argmax())
        return out

    tr = games[games['part'].str.startswith('train') & games['gid'].isin(feats)]
    rng = np.random.default_rng(7)
    Q, y, grp = [], [], []
    for pid, g in tr.groupby('pid'):
        gids = g['gid'].values
        lv = LEVELS.index(g['rank'].iloc[0])
        for s in [s for s in (5, 10, 15) if s <= len(gids)] or [len(gids)]:
            for _ in range(a.reps):
                Q.append(qfeat(rng.choice(gids, s, replace=False)))
                y.append(lv)
                grp.append(pid)
    X = pd.DataFrame(Q)
    y, grp = np.array(y), np.array(grp)
    cols = list(X.columns)
    log('===== SE rank model %s: %d pseudo-questions from %d players, %d features =====' % (a.se, len(X), len(set(grp)), len(cols)))
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def models(seed):
        return {'lr': make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000)),
                'hgb': HistGradientBoostingClassifier(max_iter=400, learning_rate=0.04, max_leaf_nodes=15,
                                                      min_samples_leaf=30, l2_regularization=1.0, early_stopping=True,
                                                      validation_fraction=0.15, random_state=seed)}
    oof = {k: np.zeros((len(X), 10)) for k in ('lr', 'hgb')}
    for k, (ia, ib) in enumerate(GroupKFold(5).split(X, y, grp)):
        for name, m in models(k).items():
            m.fit(X.iloc[ia], y[ia])
            oof[name][ib] = m.predict_proba(X.iloc[ib])
    oof['avg'] = (oof['lr'] + oof['hgb']) / 2
    res = {name: score(expected_score_decode(p), y) for name, p in oof.items()}
    best = max(res, key=res.get)
    ng = X['n_games'].values
    bp = expected_score_decode(oof[best])
    res['best'] = best
    res['by_n_games'] = {int(s): round(score(bp[ng == s], y[ng == s]), 3) for s in (5, 10, 15)}
    log('CV: %s' % json.dumps(res))
    te = games[games['part'] == 'test']
    assert te['gid'].isin(feats).all() and te['qid'].nunique() == 800
    ms = models(0)
    for m in ms.values():
        m.fit(X, y)
    TQ, ids = [], []
    for qid, g in te.groupby('qid', sort=False):
        TQ.append(qfeat(g['gid'].values))
        ids.append(qid)
    TX = pd.DataFrame(TQ)[cols]
    P = {'lr': ms['lr'].predict_proba(TX), 'hgb': ms['hgb'].predict_proba(TX)}
    P['avg'] = (P['lr'] + P['hgb']) / 2
    pred = expected_score_decode(P[best])
    order = sorted(range(len(ids)), key=lambda i: (0 if ids[i].startswith('pub') else 1, ids[i]))
    sub = pd.DataFrame({'question_id': [ids[i] for i in order], 'pred_rank': [LEVELS[pred[i]] for i in order]})
    sub.to_csv(os.path.join(OUT, 'submission_rank_se.csv'), index=False)
    np.save(os.path.join(OUT, 'test_proba_se.npy'), P[best][order])
    res['test_pred_dist'] = sub['pred_rank'].value_counts().to_dict()
    res['seconds'] = round(time.time() - t0, 1)
    log('submission written: %s' % json.dumps(res['test_pred_dist']))
    with open(os.path.join(OUT, 'rank_se_cv.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1)


if __name__ == '__main__':
    main()
