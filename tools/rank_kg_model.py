"""Rank prediction from KataGo features (kg_feats/) -> CV report and a submission.

    <env python> tools/rank_kg_model.py [--no-test]
Per game, from the player's own moves:
  * human-SL net: mean log p(move | rank profile) for 11 profiles, the curve relative to its maximum, the mean
    per-move posterior over the profiles, and the same means by game phase
  * main net: policy log p of the moves, score / winrate loss
From the opponent's moves (main net only, already computed): the same loss / policy statistics -- online opponents
are matched by rank, so the opponent's level says a lot about the player's.  HD[1] games (no komi) are played
between players one rank apart, the weaker one taking black, so the colour in HD[1] games is a feature too.
Per question: move-weighted means over its games.
Models (player-grouped 5-fold CV on pseudo-questions of 5 / 10 / 15 games built from the training players):
  * HistGradientBoosting classifier, logistic regression, and their average -> expected-score decoding
    (exact = 1, +-1 level = e^-1)
  * HistGradientBoosting regressor on the level index -> rounding
Outputs: outputs/kg/rank_kg_cv.json, outputs/kg/submission_rank_kg.csv (if all test questions have features)
"""
import argparse
import glob
import json
import math
import os
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
sys.path.insert(0, HERE)
from aicup_common import Logger  # noqa: E402

FE = os.path.join(HERE, 'kg_feats')
OUT = os.path.join(HERE, 'outputs', 'kg')
LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
E1 = math.exp(-1)
log = Logger(os.path.join(HERE, 'logs', 'rank_kg_model.log'))


def load_chunks():
    hum, mai = {}, {}
    for f in sorted(glob.glob(os.path.join(FE, 'human', 'chunk_*.npz'))):
        with np.load(f) as d:      # read each array once (NpzFile re-decompresses on every access)
            off, gid, turns, lp = d['offsets'], d['gid'], d['turns'], d['lp'].astype(np.float32)
        for i, g in enumerate(gid):
            hum[int(g)] = (turns[off[i]:off[i + 1]], lp[off[i]:off[i + 1]])
    for f in sorted(glob.glob(os.path.join(FE, 'main', 'chunk_*.npz'))):
        with np.load(f) as d:
            off, gid, lead, wr, mlp = d['offsets'], d['gid'], d['lead'], d['wr'], d['mlp'].astype(np.float32)
        for i, g in enumerate(gid):
            s = slice(off[i], off[i + 1])
            mai[int(g)] = (lead[s], wr[s], mlp[s])
    return hum, mai


def _move_stats(prefix, f, loss, wloss, ml):
    f[prefix + 'mlp_mean'] = float(np.nanmean(ml)) if len(ml) else np.nan
    f[prefix + 'mlp_med'] = float(np.nanmedian(ml)) if len(ml) else np.nan
    f[prefix + 'mlp_top'] = float(np.nanmean(ml > math.log(0.3))) if len(ml) else np.nan
    loss = np.clip(loss, -10, 60)
    f[prefix + 'loss_mean'] = float(np.nanmean(loss)) if len(loss) else np.nan
    f[prefix + 'loss_med'] = float(np.nanmedian(loss)) if len(loss) else np.nan
    f[prefix + 'loss_std'] = float(np.nanstd(loss)) if len(loss) else np.nan
    f[prefix + 'loss_p90'] = float(np.nanpercentile(loss, 90)) if len(loss) else np.nan
    for c in (1, 3, 8):
        f[prefix + 'loss_gt%d' % c] = float(np.nanmean(loss > c)) if len(loss) else np.nan
    f[prefix + 'wloss_mean'] = float(np.nanmean(wloss)) if len(wloss) else np.nan
    f[prefix + 'wloss_gt10'] = float(np.nanmean(wloss > 0.10)) if len(wloss) else np.nan


def game_features(turns, lp, lead, wr, mlp, color, hd):
    f = {}
    P = lp.shape[1]
    t = turns.astype(int)
    n_all = len(lead) - 1
    f['n_moves'] = len(t)
    with np.errstate(all='ignore'):
        m = np.nanmean(lp, axis=0)
        mx = float(np.nanmax(m))
        for j in range(P):
            f['lp_%d' % j] = m[j]
            f['lpc_%d' % j] = m[j] - mx
        f['lp_max'] = mx
        f['lp_argmax'] = float(np.nanargmax(m))
        z = lp - np.nanmax(lp, axis=1, keepdims=True)
        post = np.exp(z)
        post /= np.nansum(post, axis=1, keepdims=True)
        pm = np.nanmean(post, axis=0)
        for j in range(P):
            f['post_%d' % j] = pm[j]
        f['post_idx'] = float(np.nansum(pm * np.arange(P)))
        for name, sel in (('e', t < 60), ('m', (t >= 60) & (t < 160)), ('l', t >= 160)):
            mm = np.nanmean(lp[sel], axis=0) if sel.any() else np.full(P, np.nan)
            for j in range(P):
                f['lp%s_%d' % (name, j)] = mm[j] - (np.nanmax(mm) if sel.any() else 0)
        # main network: the player's moves and the opponent's moves
        sign = 1.0 if color == 'B' else -1.0
        _move_stats('', f, sign * (lead[t] - lead[t + 1]), sign * (wr[t] - wr[t + 1]), mlp[t])
        opp = np.setdiff1d(np.arange(n_all), t)
        _move_stats('o_', f, -sign * (lead[opp] - lead[opp + 1]), -sign * (wr[opp] - wr[opp + 1]), mlp[opp])
        f['d_loss_mean'] = f['loss_mean'] - f['o_loss_mean']
        f['d_mlp_mean'] = f['mlp_mean'] - f['o_mlp_mean']
    f['hd1'] = float(hd == 1)
    f['hd1_black'] = float(hd == 1 and color == 'B')     # the weaker side of a one-rank gap
    f['hd1_white'] = float(hd == 1 and color == 'W')
    end = float(lead[-1]) if np.isfinite(lead[-1]) else 0.0
    f['end_abs_lead'] = abs(end)
    f['won'] = float(sign * end > 0)
    f['game_len'] = n_all
    return f


def question_features(rows):
    """rows: list of per-game feature dicts -> move-weighted means + spread."""
    d = pd.DataFrame(rows)
    w = d['n_moves'].clip(lower=1).values.astype(float)
    out = {}
    for c in d.columns:
        v = d[c].values.astype(float)
        ok = ~np.isnan(v)
        out[c] = float(np.average(v[ok], weights=w[ok])) if ok.any() else np.nan
    out['n_games'] = len(d)
    if 'oi_lv1' in d and d['oi_lv1'].notna().any():    # matched opponents (training players): confident ones
        e = d.dropna(subset=['oi_lv1', 'pi_lv1'])
        for t in (0.4, 0.5):
            m = e['oi_cos1'].values > t
            out['oi_n%.1f' % t] = float(m.sum())
            out['oi_lv%.1f' % t] = float(np.average(e['oi_lv1'].values[m], weights=e['oi_cos1'].values[m])) if m.any() else np.nan
        out['oi_lv_soft_w'] = float(np.average(e['oi_lv_soft'].values, weights=np.maximum(e['oi_cos1'].values - 0.3, 1e-3)))
        out['pi_lv_soft_w'] = float(np.average(e['pi_lv_soft'].values, weights=np.maximum(e['pi_cos1'].values - 0.2, 1e-3)))
    out['argmax_std'] = float(d['lp_argmax'].std()) if len(d) > 1 else 0.0
    out['post_idx_std'] = float(d['post_idx'].std()) if len(d) > 1 else 0.0
    out['loss_mean_std'] = float(d['loss_mean'].std()) if len(d) > 1 else 0.0
    return out


def make_question_features(feats):
    """Fast numpy version of question_features() over the per-game feature dicts (same outputs)."""
    gids = list(feats)
    D = pd.DataFrame([feats[g] for g in gids])
    cols = list(D.columns)
    if 'oi_lv1' in cols:                         # identification features: use the pandas version
        return lambda gl: question_features([feats[g] for g in gl])
    F = D.values.astype(float)
    pos = {g: i for i, g in enumerate(gids)}
    w = np.clip(D['n_moves'].values.astype(float), 1, None)
    ci = {c: cols.index(c) for c in ('lp_argmax', 'post_idx', 'loss_mean')}
    se_groups = []                               # SE level log-probs: evidence summed over all moves of the question
    for pre in ('se', 'se1', 'se2'):
        for side in ('p', 'o'):
            cc = ['%s_%s_%d' % (pre, side, k) for k in range(10)]
            if all(c in cols for c in cc):
                se_groups.append(('%s_%s' % (pre, side), [cols.index(c) for c in cc]))

    def qf(gl):
        idx = [pos[g] for g in gl]
        X = F[idx]
        ww = w[idx][:, None]
        ok = ~np.isnan(X)
        num = np.where(ok, X, 0.0) * ww
        den = ok * ww
        dsum = den.sum(0)
        m = np.where(dsum > 0, num.sum(0) / np.maximum(dsum, 1e-300), np.nan)
        out = dict(zip(cols, m.tolist()))
        n = len(idx)
        out['n_games'] = n
        for name, c in (('argmax_std', 'lp_argmax'), ('post_idx_std', 'post_idx'), ('loss_mean_std', 'loss_mean')):
            v = X[:, ci[c]]
            v = v[~np.isnan(v)]
            out[name] = float(np.std(v, ddof=1)) if n > 1 and len(v) > 1 else (0.0 if n <= 1 else np.nan)
        if POST:
            for name, ii in se_groups:
                L = np.nansum(X[:, ii] * ww, 0)          # total log-likelihood per level (mean log-prob x moves)
                pp = np.exp(L - L.max())
                pp /= pp.sum()
                out['%s_postS_mean' % name] = float((pp * np.arange(10)).sum())    # summed evidence (sharp)
                out['%s_postS_argmax' % name] = float(L.argmax())
                Lm = 30.0 * L / max(float(ww.sum()), 1.0)    # tempered: mean log-prob x 30 moves
                pm = np.exp(Lm - Lm.max())
                pm /= pm.sum()
                for k in range(10):
                    out['%s_postM_%d' % (name, k)] = float(pm[k])
                out['%s_postM_mean' % name] = float((pm * np.arange(10)).sum())
                out['%s_postM_ent' % name] = float(-(pm * np.log(pm + 1e-12)).sum())
        return out
    return qf


POST = False                                     # --post: add the summed-evidence SE posterior features


def expected_score_decode(p):
    s = p.copy()
    s[:, 1:] += E1 * p[:, :-1]
    s[:, :-1] += E1 * p[:, 1:]
    return s.argmax(1)


def score(pred, true):
    d = np.abs(np.asarray(pred) - np.asarray(true))
    return float(np.mean(np.where(d == 0, 1.0, np.where(d == 1, E1, 0.0))))


def fit_cuts(r, y, iters=3):
    """Thresholds mapping the regression output to levels, tuned for the competition score (coordinate search)."""
    cuts = np.arange(9) + 0.5
    best = score(np.digitize(r, cuts), y)
    for _ in range(iters):
        for j in range(9):
            for d in np.linspace(-0.5, 0.5, 26):
                c2 = cuts.copy()
                c2[j] = j + 0.5 + d
                if (np.diff(c2) <= 0).any():
                    continue
                sc = score(np.digitize(r, c2), y)
                if sc > best:
                    best, cuts = sc, c2
    return cuts


BLEND_GRID = [(sg, lam) for sg in (0.3, 0.4, 0.5, 0.65, 0.8, 1.0) for lam in (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0)]


def blend_proba(p, r, sg, lam):
    """Mix class probabilities with a Gaussian around the regression output."""
    k = np.arange(10)[None, :]
    g = np.exp(-(k - np.asarray(r)[:, None]) ** 2 / (2 * sg * sg))
    g /= g.sum(1, keepdims=True)
    return (1 - lam) * p + lam * g


def fit_blend(p, r, y):
    return max(BLEND_GRID, key=lambda t: score(expected_score_decode(blend_proba(p, r, *t)), y))


SCORE_M = np.array([[1.0 if i == j else (E1 if abs(i - j) == 1 else 0.0) for j in range(10)] for i in range(10)])


def balanced_decode(P, caps):
    """Maximise the summed expected score under fixed level counts caps (sum = len(P))."""
    from scipy.optimize import linear_sum_assignment
    S = np.asarray(P) @ SCORE_M
    cols = np.repeat(np.arange(10), caps)
    r, c = linear_sum_assignment(-S[:, cols])
    pred = np.empty(len(P), int)
    pred[r] = cols[c]
    return pred


REG = dict(leaves=15, lr=0.04, iters=700, bag=1, min_leaf=30)


class BaggedReg:
    """Average of HistGradientBoosting regressors with different seeds (early-stopping splits)."""

    def __init__(self, seed):
        from sklearn.ensemble import HistGradientBoostingRegressor
        self.ms = [HistGradientBoostingRegressor(max_iter=REG['iters'], learning_rate=REG['lr'],
                                                 max_leaf_nodes=REG['leaves'], min_samples_leaf=REG['min_leaf'],
                                                 l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
                                                 random_state=seed * 100 + b) for b in range(REG['bag'])]

    def fit(self, X, y):
        for m in self.ms:
            m.fit(X, y)
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.ms], 0)


def make_models(seed):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return {
        'hgb': HistGradientBoostingClassifier(max_iter=500, learning_rate=0.04, max_leaf_nodes=15, min_samples_leaf=30,
                                              l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
                                              random_state=seed),
        'lr': make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                            LogisticRegression(C=0.3, max_iter=3000)),
        'reg': BaggedReg(seed),
    }


def predict_all(models, X):
    p_h = models['hgb'].predict_proba(X)
    p_l = models['lr'].predict_proba(X)
    r = models['reg'].predict(X)
    return {'hgb': p_h, 'lr': p_l, 'avg': (p_h + p_l) / 2}, r


def main():
    warnings.filterwarnings('ignore', category=RuntimeWarning)
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-test', action='store_true')
    ap.add_argument('--reps', type=int, default=2, help='pseudo-questions per player and size')
    ap.add_argument('--se', default='', help='se_feats/<name>.npz from se_infer.py: add the SE network features')
    ap.add_argument('--tag', default='', help='suffix for the output files')
    ap.add_argument('--reg', default='', help='regressor settings, e.g. leaves=31,lr=0.03,iters=1500,bag=3')
    ap.add_argument('--pg', action='store_true', help='also a per-game classifier whose log-probabilities are summed '
                    'over the question games, blended with the question-level probabilities')
    ap.add_argument('--post', action='store_true', help='SE posterior over levels from the evidence summed over the '
                    'question (10 probabilities, mean, entropy per SE model and side)')
    ap.add_argument('--opp', action='store_true', help='add the opponent / player identification features '
                    '(outputs/kg/opp_ident_<calib|test>.npz from rank_opp_ident.py)')
    a = ap.parse_args()
    global POST
    POST = a.post
    for kv in filter(None, a.reg.split(',')):
        k, v = kv.split('=')
        REG[k] = float(v) if k == 'lr' else int(v)
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    games = pd.read_csv(os.path.join(FE, 'games.csv'), dtype={'pid': str, 'qid': str})
    sgf = pd.read_pickle(os.path.join(FE, 'games_sgf.pkl')).set_index('gid')['sgf']
    hds = {int(g): (int(m.group(1)) if m else 0) for g, m in ((g, re.search(r'HD\[(\d+)\]', s)) for g, s in sgf.items())}
    hum, mai = load_chunks()
    have = set(hum) & set(mai)
    test_all = games.loc[games['part'] == 'test', 'gid']
    games = games[games['gid'].isin(have)]
    log('===== rank KataGo model: %d games with features %s =====' % (len(games), games['part'].value_counts().to_dict()))
    feats = {}
    for r in games.itertuples():
        turns, lp = hum[r.gid]
        lead, wr, mlp = mai[r.gid]
        if len(turns) == 0:
            continue
        feats[r.gid] = game_features(turns, lp, lead, wr, mlp, r.color, hds.get(r.gid, 0))
    for si, se_name in enumerate([x for x in a.se.split(',') if x]):    # several SE models: prefixes se_, se1_, ...
        pre = 'se' if si == 0 else 'se%d' % si
        with np.load(os.path.join(HERE, 'se_feats', se_name + '.npz')) as d:
            se = {k: d[k] for k in d.files}
        pos = {int(g): i for i, g in enumerate(se['gid'])}
        miss = 0
        for g, f in feats.items():
            i = pos.get(int(g))
            if i is None:
                miss += 1
                continue
            mp = se['lp_player'][i] / max(1, se['n_player'][i])
            mo = se['lp_opp'][i] / max(1, se['n_opp'][i])
            for k in range(10):
                f['%s_p_%d' % (pre, k)] = float(mp[k])
                f['%s_o_%d' % (pre, k)] = float(mo[k])
            f['%s_p_argmax' % pre] = float(mp.argmax())
            f['%s_o_argmax' % pre] = float(mo.argmax())
        log('SE features %s added as %s_* (%d games without them)' % (se_name, pre, miss))
    if a.opp:
        plevel = pd.read_csv(os.path.join(HERE, 'se_data', 'players.csv')).set_index('idx')['level']
        n_id = 0
        for name in ('calib', 'test'):
            with np.load(os.path.join(OUT, 'opp_ident_%s.npz' % name)) as d:
                oi = {k: d[k] for k in d.files}
            for i, g in enumerate(oi['gid']):
                f = feats.get(int(g))
                if f is None:
                    continue
                for side, pre in (('opp', 'oi'), ('player', 'pi')):
                    top, cos = oi[side + '_top'][i], oi[side + '_cos'][i].astype(float)
                    lv = plevel.reindex(top).values.astype(float)
                    w = np.exp(20 * (cos - cos.max()))
                    f[pre + '_cos1'] = cos[0]
                    f[pre + '_gap'] = cos[0] - cos[1]
                    f[pre + '_lv1'] = lv[0]
                    f[pre + '_lv_soft'] = float((w * lv).sum() / w.sum())
                n_id += 1
        log('identification features added for %d games' % n_id)
    tr = games[games['part'].str.startswith('train') & games['gid'].isin(feats)]
    qfun = make_question_features(feats)
    rng = np.random.default_rng(7)
    Q, y, grp, picks = [], [], [], []
    for pid, g in tr.groupby('pid'):
        gids = g['gid'].values
        lv = LEVELS.index(g['rank'].iloc[0])
        sizes = [s for s in (5, 10, 15) if s <= len(gids)] or [len(gids)]
        for s in sizes:
            for _ in range(a.reps):
                pick = rng.choice(gids, size=s, replace=False)
                Q.append(qfun(pick))
                y.append(lv)
                grp.append(pid)
                picks.append(pick)
    X = pd.DataFrame(Q)
    y = np.array(y)
    grp = np.array(grp)
    cols = list(X.columns)
    log('pseudo-questions: %d from %d players; %d features' % (len(X), len(set(grp)), len(cols)))
    from sklearn.model_selection import GroupKFold
    oof = {k: np.zeros((len(X), 10)) for k in ('hgb', 'lr', 'avg')}
    oof_r = np.zeros(len(X))
    folds = list(GroupKFold(5).split(X, y, grp))
    for k, (a_idx, b_idx) in enumerate(folds):
        ms = make_models(k)
        for m in ms.values():
            m.fit(X.iloc[a_idx], y[a_idx])
        ps, r = predict_all(ms, X.iloc[b_idx])
        for name in oof:
            oof[name][b_idx] = ps[name]
        oof_r[b_idx] = r
    res = {'questions': int(len(X)), 'players': int(len(set(grp))), 'features': len(cols), 'reg': dict(REG), 'scores': {}}
    for name, p in oof.items():
        res['scores'][name + '_es'] = score(expected_score_decode(p), y)
        res['scores'][name + '_argmax'] = score(p.argmax(1), y)
    res['scores']['reg_round'] = score(np.clip(np.rint(oof_r), 0, 9), y)
    # tuned decoders, scored honestly: parameters fitted on the out-of-fold predictions of the other folds
    nest_cut = np.zeros(len(y), int)
    nest_blend = np.zeros(len(y), int)
    for a_idx, b_idx in folds:
        nest_cut[b_idx] = np.digitize(oof_r[b_idx], fit_cuts(oof_r[a_idx], y[a_idx]))
        t = fit_blend(oof['avg'][a_idx], oof_r[a_idx], y[a_idx])
        nest_blend[b_idx] = expected_score_decode(blend_proba(oof['avg'][b_idx], oof_r[b_idx], *t))
    res['scores']['reg_cut'] = score(nest_cut, y)
    res['scores']['blend_es'] = score(nest_blend, y)
    # if the level counts were known (balanced test?): expected-score decoding under those counts
    nest_p = np.zeros((len(y), 10))
    for a_idx, b_idx in folds:
        t = fit_blend(oof['avg'][a_idx], oof_r[a_idx], y[a_idx])
        nest_p[b_idx] = blend_proba(oof['avg'][b_idx], oof_r[b_idx], *t)
    res['blend_bal_known_counts'] = score(balanced_decode(nest_p, np.bincount(y, minlength=10)), y)
    np.savez(os.path.join(OUT, 'oof%s.npz' % a.tag), nest_p=nest_p, y=y, grp=np.asarray(grp).astype(str),
             n_games=X['n_games'].values)
    if a.pg:          # per-game classifier, folds by player as above; question = sum of the games' log-probabilities
        from sklearn.ensemble import HistGradientBoostingClassifier
        g_ids = tr['gid'].values
        g_lv = tr['rank'].map(LEVELS.index).values
        g_pid = tr['pid'].values
        gcols = sorted(set().union(*[feats[g].keys() for g in g_ids]))
        GX = pd.DataFrame([feats[g] for g in g_ids]).reindex(columns=gcols)
        fold_of = {}
        for k, (a_idx, b_idx) in enumerate(folds):
            for pp in set(grp[b_idx]):
                fold_of[pp] = k
        gfold = np.array([fold_of[pp] for pp in g_pid])

        def pg_model(seed):
            return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40,
                                                  l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
                                                  random_state=seed)
        lp_game = np.zeros((len(g_ids), 10))
        for k in range(5):
            m = pg_model(k)
            m.fit(GX[gfold != k], g_lv[gfold != k])
            lp_game[gfold == k] = np.log(np.clip(m.predict_proba(GX[gfold == k]), 1e-6, 1.0))
        gpos = {g: i for i, g in enumerate(g_ids)}
        S_pg = np.array([lp_game[[gpos[g] for g in pk]].sum(0) for pk in picks])

        def pg_proba(S, tau):
            Z = tau * (S - S.max(1, keepdims=True))
            P = np.exp(Z)
            return P / P.sum(1, keepdims=True)
        PG_GRID = [(tau, lam) for tau in (0.1, 0.2, 0.35, 0.5, 1.0) for lam in (0.0, 0.2, 0.35, 0.5, 0.7, 1.0)]

        def fit_pg(idx):
            return max(PG_GRID, key=lambda t: score(expected_score_decode(
                (1 - t[1]) * nest_p[idx] + t[1] * pg_proba(S_pg[idx], t[0])), y[idx]))
        nest_pg = np.zeros(len(y), int)
        nest_pgp = np.zeros((len(y), 10))
        for a_idx, b_idx in folds:
            tau, lam = fit_pg(a_idx)
            nest_pgp[b_idx] = (1 - lam) * nest_p[b_idx] + lam * pg_proba(S_pg[b_idx], tau)
            nest_pg[b_idx] = expected_score_decode(nest_pgp[b_idx])
        res['scores']['pgblend_es'] = score(nest_pg, y)
        res['pg_alone_es'] = max(score(expected_score_decode(pg_proba(S_pg, t)), y) for t in (0.1, 0.2, 0.35, 0.5, 1.0))
        res['pgblend_bal_known_counts'] = score(balanced_decode(nest_pgp, np.bincount(y, minlength=10)), y)
        pg_all = fit_pg(np.arange(len(y)))
        res['pg_params'] = list(pg_all)
    cuts_all = fit_cuts(oof_r, y)
    blend_all = fit_blend(oof['avg'], oof_r, y)
    res['cuts'] = [round(float(c), 3) for c in cuts_all]
    res['blend'] = list(blend_all)
    best = max(res['scores'], key=res['scores'].get)
    res['best'] = best
    if best == 'reg_round':
        bp = np.clip(np.rint(oof_r), 0, 9).astype(int)
    elif best == 'reg_cut':
        bp = nest_cut
    elif best == 'blend_es':
        bp = nest_blend
    elif best == 'pgblend_es':
        bp = nest_pg
    else:
        nm, how = best.rsplit('_', 1)
        bp = expected_score_decode(oof[nm]) if how == 'es' else oof[nm].argmax(1)
    res['best_exact'] = float(np.mean(bp == y))
    res['best_by_level'] = {LEVELS[i]: round(score(bp[y == i], y[y == i]), 3) for i in range(10) if (y == i).any()}
    ng = X['n_games'].values
    res['best_by_n_games'] = {int(s): round(score(bp[ng == s], y[ng == s]), 3) for s in sorted(set(ng)) if (ng == s).sum() > 20}
    cm = np.zeros((10, 10), int)
    for t_, p_ in zip(y, bp):
        cm[t_, p_] += 1
    res['confusion_rows_true'] = cm.tolist()
    log('CV: %s' % json.dumps({k: v for k, v in res.items() if k != 'confusion_rows_true'}, ensure_ascii=False))
    # final models + test submission
    test = games[games['part'] == 'test']
    n_test_q = test['qid'].nunique()
    complete = len(test_all) > 0 and test_all.isin(list(feats)).all()
    if not a.no_test and n_test_q == 800 and complete:
        ms = make_models(0)
        for m in ms.values():
            m.fit(X, y)
        TQ, ids = [], []
        for qid, g in test.groupby('qid', sort=False):
            TQ.append(qfun(g['gid'].values))
            ids.append(qid)
        TX = pd.DataFrame(TQ)[cols]
        ps, r = predict_all(ms, TX)
        pb = blend_proba(ps['avg'], r, *blend_all)
        if a.pg:
            m = pg_model(0)
            m.fit(GX, g_lv)
            tg = [g['gid'].values for _, g in test.groupby('qid', sort=False)]
            allg = np.concatenate(tg)
            lpt = np.log(np.clip(m.predict_proba(pd.DataFrame([feats[g] for g in allg]).reindex(columns=gcols)), 1e-6, 1.0))
            tpos = {g: i for i, g in enumerate(allg)}
            S_t = np.array([lpt[[tpos[g] for g in gl]].sum(0) for gl in tg])
            pb_pg = (1 - pg_all[1]) * pb + pg_all[1] * pg_proba(S_t, pg_all[0])
        if best == 'reg_round':
            pred = np.clip(np.rint(r), 0, 9).astype(int)
        elif best == 'reg_cut':
            pred = np.digitize(r, cuts_all)
        elif best == 'blend_es':
            pred = expected_score_decode(pb)
        elif best == 'pgblend_es':
            pred = expected_score_decode(pb_pg)
            pb = pb_pg
        else:
            nm, how = best.rsplit('_', 1)
            pred = expected_score_decode(ps[nm]) if how == 'es' else ps[nm].argmax(1)
        order = sorted(range(len(ids)), key=lambda i: (0 if ids[i].startswith('pub') else 1, ids[i]))
        sub = pd.DataFrame({'question_id': [ids[i] for i in order], 'pred_rank': [LEVELS[pred[i]] for i in order]})
        sub.to_csv(os.path.join(OUT, 'submission_rank_kg%s.csv' % a.tag), index=False)
        pred_bal = balanced_decode(pb, np.full(10, len(pb) // 10))
        sub_b = pd.DataFrame({'question_id': [ids[i] for i in order], 'pred_rank': [LEVELS[pred_bal[i]] for i in order]})
        sub_b.to_csv(os.path.join(OUT, 'submission_rank_kg%s_bal.csv' % a.tag), index=False)
        res['test_bal_agree'] = float(np.mean(pred_bal == pred))
        np.save(os.path.join(OUT, 'test_proba_avg%s.npy' % a.tag), ps['avg'][order])
        np.save(os.path.join(OUT, 'test_blend%s.npy' % a.tag), pb[order])
        with open(os.path.join(OUT, 'test_ids%s.json' % a.tag), 'w', encoding='utf-8') as f:
            json.dump([ids[i] for i in order], f)
        np.save(os.path.join(OUT, 'test_reg%s.npy' % a.tag), np.asarray(r)[order])
        res['test'] = {'model': best, 'rows': len(sub), 'pred_dist': sub['pred_rank'].value_counts().to_dict()}
        log('test submission written: %s' % res['test'])
    else:
        log('test features incomplete: %d/%d test games have features' % (int(test_all.isin(list(feats)).sum()), len(test_all)))
    res['seconds'] = round(time.time() - t0, 1)
    with open(os.path.join(OUT, 'rank_kg_cv%s.json' % a.tag), 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
