"""Fine-tune the test2 combination under the Sinkhorn normalisation (CPU), on the pid_t2eval.py split.

    <env python> tools/pid_t2tune.py [--seeds 0,1,2,3,4,5]
One query per candidate, 100 queries each of 1, 2, 3, 3 games (the split holds 3 games per candidate out).
Grid: fingerprint weight w, Sinkhorn temperature T, iterations n, column target (x 400/600), and the weights of
the three style nets (st1, st2, st3).  Reports the mean decay score over both pools and all seeds.
"""
import argparse
import collections
import itertools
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
from pid_t2eval import CSV, POOLS2, decay_score, split, style_embeddings, style_scores, zrow  # noqa: E402

log = Logger(os.path.join(HERE, 'logs', 'pid_t2tune.log'))


def sink(M, T, n, col=1.0):
    L = M / T
    L = L - L.max(1, keepdims=True)
    for _ in range(n):
        L = L - np.log(np.exp(L).sum(1, keepdims=True))
        L = L - np.log(np.exp(L).sum(0, keepdims=True)) + np.log(col * M.shape[0] / M.shape[1])
    return L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='0,1,2,3,4,5')
    ap.add_argument('--styles', default='style_st1_best,style_st2_best,style_st3_best')
    ap.add_argument('--t2fit', action='store_true', help='whitening fitted on the pub2 / priv2 candidates only')
    ap.add_argument('--quick', action='store_true', help='only the current setting and a few neighbours')
    ap.add_argument('--held', type=int, default=3, help='held-out games per candidate (references = 10 - held)')
    ap.add_argument('--sizes', default='1,2,3,3', help='query sizes, 100 queries each (each <= held)')
    ap.add_argument('--sw', default='', help='style weight sets, e.g. 0-0-0-1,1-0-1-4 (one weight per style)')
    ap.add_argument('--ws', default='', help='fingerprint weights to try, e.g. 0.25,0.3,0.35')
    ap.add_argument('--tn', default='', help='Sinkhorn settings T:n, e.g. 0.35:3,0.5:3')
    a = ap.parse_args()
    from pid_combine import FP_ALPHA_RAW2, FP_W_RAW2
    from pid_fp import Index
    from pid_fp_raw import all2_tokens
    t0 = time.time()
    names = a.styles.split(',')
    embs = style_embeddings(names, False, ('pub2_cand', 'priv2_cand') if a.t2fit else None)
    cases = []
    for g in POOLS2:
        d = pd.read_csv('tests/player_identification_%s.csv' % CSV[g])
        ids = np.array(sorted(d['player_id'].astype(str).unique()))
        pos = {p: i for i, p in enumerate(ids)}
        player = d['player_id'].astype(str).map(pos).values
        colour = (d['color'].values == 'W').astype(int)
        toks = [all2_tokens(s, c) for s, c in zip(d['sgf_content'].values, d['color'].values)]
        for seed in [int(x) for x in a.seeds.split(',')]:
            refs, held, qc = split(player, seed, n_held=a.held)
            rows = [i for p in range(len(ids)) for i in refs[p]]
            index = Index([toks[i] for i in rows], [int(player[i]) for i in rows])
            sizes = np.repeat([int(x) for x in a.sizes.split(',')], 100)
            qrows = [held[p][:q] for p, q in zip(qc, sizes)]
            F = zrow([index.score([toks[i] for i in r], FP_W_RAW2, FP_ALPHA_RAW2) for r in qrows])
            Ss = [style_scores(st['%s_cand' % g], colour, refs, qrows, 'base') for st in embs]
            cases.append((g, seed, F, Ss, list(qc)))
        log('%s scored (%.0f s)' % (g, time.time() - t0))
    res = {}
    style_w = [(1, 1, 1), (2, 1, 1), (1, 0, 1), (2, 1, 2), (1, 1, 2), (1, 0.5, 1)][:1 if len(names) != 3 else 6]
    if len(names) not in (1, 3):
        style_w = [tuple([1] * len(names))]
    if len(names) == 1:
        style_w = [(1,)]
    grid = list(itertools.product((0.35, 0.5, 0.7), (2, 3, 5), (0.8, 1.0, 1.25)))
    if a.quick:
        style_w = style_w[:1]
        grid = [(0.5, 3, 1.0), (0.35, 3, 1.0), (0.7, 3, 1.0)]
    if a.sw:
        style_w = [tuple(float(x) for x in t.split('-')) for t in a.sw.split(',')]
    if a.tn:
        grid = [(float(t.split(':')[0]), int(t.split(':')[1]), 1.0) for t in a.tn.split(',')]
    wlist = [float(x) for x in a.ws.split(',')] if a.ws else (0.3, 0.35, 0.4, 0.45, 0.5)
    for sw in style_w:
        for w in wlist:
            for T, n, col in grid:
                key = 'sw%s_w%.2f_T%.2f_n%d_c%.2f' % ('-'.join('%g' % x for x in sw), w, T, n, col)
                sc = []
                for g, seed, F, Ss, truth in cases:
                    S = zrow(sum(x * s for x, s in zip(sw, Ss)) / sum(sw))
                    sc.append(decay_score(sink(w * F + (1 - w) * S, T, n, col), truth)[0])
                res[key] = round(float(np.mean(sc)), 4)
            # reference without normalisation
            sc = [decay_score(w * F + (1 - w) * zrow(sum(x * s for x, s in zip(sw, Ss)) / sum(sw)), truth)[0]
                  for g, seed, F, Ss, truth in cases]
            res['sw%s_w%.2f_plain' % ('-'.join('%g' % x for x in sw), w)] = round(float(np.mean(sc)), 4)
        log('style weights %s done (%.0f s)' % (sw, time.time() - t0))
    top = sorted(res.items(), key=lambda kv: -kv[1])
    log('top 25: %s' % json.dumps(dict(top[:25])))
    for sw in style_w:
        tag = 'sw%s_' % '-'.join('%g' % x for x in sw)
        best_k = max((k for k in res if k.startswith(tag)), key=lambda k: res[k])
        log('best for %s: %s = %.4f' % (tag[:-1], best_k, res[best_k]))
    cur = 'sw%s_w0.40_T0.50_n3_c1.00' % '-'.join('%g' % x for x in style_w[0])
    log('%s current setting (%s): %s | plain w0.40: %s' % (a.styles, cur, res.get(cur),
                                                         res.get(cur.replace('_T0.50_n3_c1.00', '_plain'))))
    log('done (%.0f s)' % (time.time() - t0))


if __name__ == '__main__':
    main()
