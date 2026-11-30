"""Do the same players appear in several player-identification pools?  (CPU, fingerprints; statistics only.)

    <env python> tools/pid_cross_check.py   -> logs/pid_cross_check.log
Index = the 100-game candidates of a test pool (pub / priv, 400 players).  Query = 10 games of one candidate of
another pool.  The query's best-candidate z-score (best score minus the mean, over the std) is compared with
  * a reference: 10 held-out games of a pool's own player against an index of that pool built from the other 90
    games (a true match), and
  * a null: candidates of the other test pool (pub vs priv) -- if those pools share no players.
Then the share of test2 candidates (pub2 / priv2, 10 games each) whose z-score looks like a true match.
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

log = Logger(os.path.join(HERE, 'logs', 'pid_cross_check.log'))
FILES = {'pub': 'candidates_public', 'priv': 'candidates_private', 'pub2': 'candidates2_public',
         'priv2': 'candidates2_private'}


def zbest(s):
    o = np.sort(s)[::-1]
    return (o[0] - s.mean()) / max(s.std(), 1e-9), (o[0] - o[1]) / max(s.std(), 1e-9)


def main():
    t0 = time.time()
    pools = {}
    for g, f in FILES.items():
        d = pd.read_csv('tests/player_identification_%s.csv' % f)
        toks = [all_tokens(s, c) for s, c in zip(d['sgf_content'].values, d['color'].values)]
        by = collections.defaultdict(list)
        for i, p in enumerate(d['player_id'].values):
            by[p].append(i)
        pools[g] = (toks, by)
        log('%s: %d games, %d players (%.0f s)' % (g, len(toks), len(by), time.time() - t0))
    rng = np.random.default_rng(0)
    idx_full = {}
    for g in ('pub', 'priv'):
        toks, by = pools[g]
        idx_full[g] = Index([toks[i] for p in by for i in by[p]], [p for p in by for _ in by[p]])
    # reference: true matches (10 held-out games vs the other 90 of the same pool)
    toks, by = pools['pub']
    ref_t, ref_p, held = [], [], {}
    for p, idx in by.items():
        idx = list(rng.permutation(idx))
        held[p] = idx[:10]
        ref_t += [toks[i] for i in idx[10:]]
        ref_p += [p] * (len(idx) - 10)
    idx90 = Index(ref_t, ref_p)
    zr = np.array([zbest(idx90.score([toks[i] for i in held[p]], FINAL_W, FINAL_ALPHA)) for p in list(by)[:200]])
    log('reference (true match, pub 10 vs 90): z best q05 %.2f q50 %.2f | gap-z q05 %.2f q50 %.2f' % (
        np.quantile(zr[:, 0], 0.05), np.median(zr[:, 0]), np.quantile(zr[:, 1], 0.05), np.median(zr[:, 1])))
    results = {}
    for qg, ig in (('priv', 'pub'), ('pub', 'priv'), ('pub2', 'pub'), ('pub2', 'priv'), ('priv2', 'pub'), ('priv2', 'priv')):
        toks, by = pools[qg]
        players = list(by)
        if len(players) > 200:
            players = [players[i] for i in rng.choice(len(players), 200, replace=False)]
        z = []
        for p in players:
            pick = by[p] if len(by[p]) <= 10 else list(rng.choice(by[p], 10, replace=False))
            z.append(zbest(idx_full[ig].score([toks[i] for i in pick], FINAL_W, FINAL_ALPHA)))
        z = np.array(z)
        results[(qg, ig)] = z
        thr = np.quantile(zr[:, 1], 0.05)
        log('%s candidates (10 games) vs %s index: z best q50 %.2f q90 %.2f q99 %.2f | gap-z q50 %.2f q90 %.2f | '
            'share with gap-z above the reference q05 (%.2f): %.3f' % (
                qg, ig, np.median(z[:, 0]), np.quantile(z[:, 0], 0.9), np.quantile(z[:, 0], 0.99), np.median(z[:, 1]),
                np.quantile(z[:, 1], 0.9), thr, float((z[:, 1] > thr).mean())))
    log('done (%.0f s)' % (time.time() - t0))


if __name__ == '__main__':
    main()
