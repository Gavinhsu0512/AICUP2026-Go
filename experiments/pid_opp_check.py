"""Do players meet the same opponents again?  Identify the candidate from the OPPONENT's side of the games (CPU).

    <env python> tools/pid_opp_check.py   -> logs/pid_opp_check.log
On the labelled public candidate pool (same split as pid_fp_tune.py: 10 reference games per candidate, queries of
1/2/3/5 other games), fingerprint tokens are computed for the opponent (white) instead of the player; if the
candidate is found far above chance (5 / n_candidates for top-5), recurring opponents are a usable signal.
"""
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
from pid_fp import Index, comp_rank_score  # noqa: E402
from pid_fp_raw import all_tokens  # noqa: E402

log = Logger(os.path.join(HERE, 'logs', 'pid_opp_check.log'))
W_ALL = {'pre': 0.25, 'own': 0.5, 'cor': 0.6, 'pt': 0.4, 'rep': 0.15, 'rown': 1.0, 'rpre': 0.15, 'rcor': 1.0, 'rpt': 0.3, 'hd': 1.0}
# token types built from the opponent's own moves only (no whole-board sequences, which contain the player's moves too)
W = {'own': 0.5, 'rown': 1.0, 'pt': 0.4, 'rpt': 0.3, 'rcor': 1.0}


def main():
    t0 = time.time()
    d = pd.read_csv('tests/player_identification_candidates_public.csv')
    opp = [('W' if c == 'B' else 'B') for c in d['color'].values]
    toks = [all_tokens(s, c) for s, c in zip(d['sgf_content'].values, opp)]
    log('tokenised %d games from the opponent side (%.0f s)' % (len(toks), time.time() - t0))
    by = collections.defaultdict(list)
    for i, p in enumerate(d['player_id'].values):
        by[p].append(i)
    for n_ref, sizes in ((10, (1, 2, 3, 5)), (80, (5, 10, 20))):
        rng = np.random.default_rng(0)
        ref_t, ref_p, rest = [], [], {}
        for p, idx in by.items():
            idx = list(rng.permutation(idx))
            ref_t += [toks[i] for i in idx[:n_ref]]
            ref_p += [p] * n_ref
            rest[p] = idx[n_ref:]
        index = Index(ref_t, ref_p)
        out = {}
        for q in sizes:
            sc, top1 = [], []
            for p, idx in rest.items():
                pick = rng.choice(idx, q, replace=False)
                qt = [{t for t in toks[i] if t[0] in W} for i in pick]
                s, t1 = comp_rank_score(index.score(qt, W, 1 / 12), index.pidx[p])
                sc.append(s)
                top1.append(t1)
            out['q%d' % q] = (round(float(np.mean(sc)), 4), round(float(np.mean(top1)), 4))
        log('opponent-only tokens %s, %d refs: %s (chance top-5 %.4f)' % (sorted(W), n_ref, json.dumps(out), 5 / len(by)))
    log('done (%.0f s)' % (time.time() - t0))


if __name__ == '__main__':
    main()
