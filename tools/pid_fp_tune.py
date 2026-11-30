"""Tune the fingerprint weights (pid_fp.py) on the labelled public candidate pool: tokenise once, then score the
simulated queries of both scenarios (80 references / 5-20 game queries, 10 references / 1-5 game queries) for a
coordinate-wise search over the token-type weights and alpha.

    <env python> tools/pid_fp_tune.py   -> logs/pid_fp_tune.log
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
from pid_fp import Index, comp_rank_score, tokens  # noqa: E402

log = Logger(os.path.join(HERE, 'logs', 'pid_fp_tune.log'))


def main():
    t0 = time.time()
    d = pd.read_csv('tests/player_identification_candidates_public.csv')
    toks = [tokens(s, c) for s, c in zip(d['sgf_content'].values, d['color'].values)]
    log('tokenised %d games (%.0f s)' % (len(toks), time.time() - t0))
    by = collections.defaultdict(list)
    for i, p in enumerate(d['player_id'].values):
        by[p].append(i)
    setups = []
    for n_ref, sizes in ((80, (5, 10, 15, 20)), (10, (1, 2, 3, 5))):
        rng = np.random.default_rng(0)
        ref_t, ref_p, rest = [], [], {}
        for p, idx in by.items():
            idx = list(rng.permutation(idx))
            ref_t += [toks[i] for i in idx[:n_ref]]
            ref_p += [p] * n_ref
            rest[p] = idx[n_ref:]
        index = Index(ref_t, ref_p)
        queries = []
        for q in sizes:
            for p, idx in rest.items():
                queries.append((q, [toks[i] for i in rng.choice(idx, q, replace=False)], index.pidx[p]))
        setups.append((n_ref, index, queries))

    def evaluate(w, alpha):
        out = {}
        for n_ref, index, queries in setups:
            acc = collections.defaultdict(list)
            for q, qt, t in queries:
                acc[q].append(comp_rank_score(index.score(qt, w, alpha), t)[0])
            out['ref%d' % n_ref] = round(float(np.mean([np.mean(v) for v in acc.values()])), 4)
            for q, v in acc.items():
                out['ref%d_q%d' % (n_ref, q)] = round(float(np.mean(v)), 4)
        out['both'] = round((out['ref80'] + out['ref10']) / 2, 4)
        return out

    w = {'pre': 1.0, 'own': 0.5, 'cor': 0.7, 'pt': 0.3, 'rep': 0.3}
    alpha = 1.0
    best = evaluate(w, alpha)
    log('start w=%s alpha=%g: %s' % (w, alpha, json.dumps(best)))
    grid = {'pre': (0.5, 2.0), 'own': (0.0, 1.0), 'cor': (0.3, 1.5), 'pt': (0.0, 0.8), 'rep': (0.0, 0.8)}
    for rnd in range(2):
        for k, vals in grid.items():
            for v in vals:
                w2 = dict(w)
                w2[k] = v if rnd == 0 else (w[k] + v) / 2      # second round: halfway steps
                r = evaluate(w2, alpha)
                log('try %s=%.3f: both %.4f (ref80 %.4f, ref10 %.4f)' % (k, w2[k], r['both'], r['ref80'], r['ref10']))
                if r['both'] > best['both']:
                    best, w = r, w2
        for a2 in (alpha / 3, alpha * 3):
            r = evaluate(w, a2)
            log('try alpha=%.3f: both %.4f' % (a2, r['both']))
            if r['both'] > best['both']:
                best, alpha = r, a2
        log('round %d best w=%s alpha=%g: %s (%.0f s)' % (rnd, w, alpha, json.dumps(best), time.time() - t0))
    log('FINAL --w %s --alpha %g' % (','.join('%s=%g' % kv for kv in w.items()), alpha))


if __name__ == '__main__':
    main()
