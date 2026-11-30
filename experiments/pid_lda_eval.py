"""Compare embedding post-processing for player identification (CPU): PCA half-whitening vs supervised WCCN / LDA
fitted on the labelled candidates of the other pools.   <env python> tools/pid_lda_eval.py [--styles ...]
-> logs/pid_lda_eval.log (test2-like average without assignment and test-like average with assignment, w = 0.3-0.5)"""
import argparse
import json
import os
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'tools'))
import pid_combine as pc  # noqa: E402
from aicup_common import Logger  # noqa: E402
from pid_fp_raw import all2_tokens  # noqa: E402

log = Logger(os.path.join(HERE, 'logs', 'pid_lda_eval.log'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--styles', default='style_st1_best')
    ap.add_argument('--configs', default='half;wccn:0.1;lda:128:0.1;lda:64:0.1;lda:128:0.3;lda:32:0.1')
    a = ap.parse_args()
    t0 = time.time()
    d = pd.read_csv('tests/player_identification_candidates_public.csv')
    toks = [all2_tokens(s, c) for s, c in zip(d['sgf_content'].values, d['color'].values)]
    log('tokenised (%.0f s); styles %s' % (time.time() - t0, a.styles))
    for cfg in a.configs.split(';'):
        parts = cfg.split(':')
        whiten = parts[0]
        if whiten == 'wccn':                     # wccn:shrink[:power]
            pc.LDA.update(shrink=float(parts[1]), power=float(parts[2]) if len(parts) > 2 else 0.5)
        elif whiten == 'lda':                    # lda:dim:shrink[:power]
            pc.LDA.update(dim=int(parts[1]), shrink=float(parts[2]), power=float(parts[3]) if len(parts) > 3 else 0.5)
        out = {}
        for seed in (0, 1):
            res = pc.evaluate(a.styles, seed=seed, whiten=whiten, raw2=True, toks=toks)
            for w in ('0.30', '0.40', '0.50'):
                out.setdefault(w, []).append((res['w%s' % w]['test2_avg'], res['w%s+as' % w]['test_avg']))
        summ = {w: (round(sum(x[0] for x in v) / 2, 4), round(sum(x[1] for x in v) / 2, 4)) for w, v in out.items()}
        log('%-14s test2 / test(+as) by w: %s (%.0f s)' % (cfg, json.dumps(summ), time.time() - t0))


if __name__ == '__main__':
    main()
