"""Do the test2 candidates include players of the test pools (100 black games each)?  (CPU, statistics only)

    <env python> tools/pid_pool_overlap.py
With the style ensemble (half-whitened), the centroid of a test2 candidate's black games is compared with the
centroids of all candidates of a test pool.  Reference distributions:
  true   = a test-pool candidate's 5 random games vs the centroids built from its other games (same player),
  null   = calibration players (never in any pool) vs the same test pool.
If a share of the test2 candidates scores like 'true' (a z-score of the best match far above 'null'), the pools
share players.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'tools'))
from aicup_common import Logger  # noqa: E402
from pid_combine import fit_whitener, unit  # noqa: E402

log = Logger(os.path.join(HERE, 'logs', 'pid_pool_overlap.log'))
STYLES = ('style_st1_best', 'style_st2_best', 'style_st3_best')


def q(x):
    return ' '.join('%s%.2f' % (k, v) for k, v in zip(('q50:', 'q90:', 'q95:', 'q99:', 'max:'), np.quantile(x, [0.5, 0.9, 0.95, 0.99, 1.0])))


def main():
    who = {}
    for g in ('pub2', 'priv2'):
        with np.load(os.path.join(HERE, 'se_data', 'pid_%s_cand.npz' % g), allow_pickle=True) as f:
            who[g] = f['who'].astype(int)
    sts = []
    for name in STYLES:
        with np.load(os.path.join(HERE, 'se_feats', name + '.npz')) as f:
            st = {k: f[k] for k in f.files}
        keys = [k for k in st if k.endswith(('_cand', '_query')) and not k.startswith('calib')]
        tf = fit_whitener(np.concatenate([st[k] for k in keys]).astype(np.float32), 128, 0.25)
        out = {k: tf(st[k].astype(np.float32)) for k in keys + ['calibB']}
        out.update({k: st[k] for k in st if k.endswith('_player')})
        sts.append(out)
    rng = np.random.default_rng(0)

    def cents(key, rows_by_player):
        return [np.array([unit(st[key][r].mean(0)) for r in rows_by_player]) for st in sts]

    def zbest(A, B):
        """A, B: lists (per net) of centroid arrays.  Ensemble similarity, z-scored per row; returns best z and gap."""
        S = np.mean([a @ b.T for a, b in zip(A, B)], 0)
        Z = (S - S.mean(1, keepdims=True)) / S.std(1, keepdims=True)
        srt = np.sort(Z, 1)
        return srt[:, -1], srt[:, -1] - srt[:, -2], Z.argmax(1)

    for tp in ('pub', 'priv'):
        P = sts[0]['%s_cand_player' % tp]
        by = [np.flatnonzero(P == i) for i in range(P.max() + 1)]
        # reference 'true': 5 games of each test-pool player vs centroids of the other games
        perm = [rng.permutation(r) for r in by]
        five, rest = [r[:5] for r in perm], [r[5:] for r in perm]
        Bt = cents('%s_cand' % tp, rest)
        z5, gap5, am = zbest(cents('%s_cand' % tp, five), Bt)
        acc = float(np.mean(am == np.arange(len(by))))
        log('[%s] true (5 games vs own other games): best z %s | gap %s | top-1 acc %.3f' % (tp, q(z5), q(gap5), acc))
        Ball = cents('%s_cand' % tp, by)
        # null: calibration players, 5 random games
        cp = sts[0]['calibB_player']
        cby = [np.flatnonzero(cp == i) for i in np.unique(cp)]
        cby = [rng.choice(r, 5, replace=False) for r in cby if len(r) >= 5]
        zn, gapn, _ = zbest(cents('calibB', cby), Ball)
        thr = float(np.quantile(zn, 0.99))
        log('[%s] null (calibration players, 5 games): best z %s | gap %s' % (tp, q(zn), q(gapn)))
        for g in ('pub2', 'priv2'):
            gp = sts[0]['%s_cand_player' % g]
            rows = []
            for i in range(gp.max() + 1):
                r = np.flatnonzero((gp == i) & (who[g] == 0))
                rows.append(r if len(r) else np.flatnonzero(gp == i))
            nb = np.array([len(np.flatnonzero((gp == i) & (who[g] == 0))) for i in range(gp.max() + 1)])
            zg, gapg, _ = zbest(cents('%s_cand' % g, rows), Ball)
            m = nb >= 3
            log('[%s] %s candidates (their black games, >=3: %d): best z %s | gap %s | share above null q99 (%.2f): %.3f' % (
                tp, g, int(m.sum()), q(zg[m]), q(gapg[m]), thr, float(np.mean(zg[m] > thr))))
            # the test2 questions (all games) against the test pool
            qq = sts[0]['%s_query_question' % g]
            qrows = [np.flatnonzero(qq == i) for i in range(qq.max() + 1)]
            zq, gq, _ = zbest(cents('%s_query' % g, qrows), Ball)
            log('[%s] %s questions: best z %s | share above null q99: %.3f' % (tp, g, q(zq), float(np.mean(zq > thr))))
    log('done')


if __name__ == '__main__':
    main()
