"""Question/candidate normalisations of the combined score for test2 (CPU), on the pid_t2eval.py split.

    <env python> tools/pid_t2norm.py [--seeds 0,1,2]
The split has one query per candidate (injective, like a pool where no candidate is asked twice).  Variants:
  hub b,k   subtract b * mean of each candidate's k best scores over the questions (CSLS)
  colz      z-score every candidate column over the questions, then rows again
  sink T,n  Sinkhorn: P = exp(M / T); n times: rows to 1, columns to n_q / n_c; score = log P
  assign    linear assignment (each candidate at most one question), assigned candidate first
"""
import argparse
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
from pid_t2eval import CSV, POOLS2, SIZES, decay_score, split, style_embeddings, style_scores, zrow  # noqa: E402

log = Logger(os.path.join(HERE, 'logs', 'pid_t2norm.log'))  # noqa


def hub(M, k=10, beta=1.0):
    k = min(k, M.shape[0])
    return M - beta * np.sort(M, 0)[-k:].mean(0)[None, :]


def colz(M):
    C = (M - M.mean(0, keepdims=True)) / (M.std(0, keepdims=True) + 1e-9)
    return zrow(C)


def sink(M, T, n):
    L = M / T
    L = L - L.max(1, keepdims=True)
    for _ in range(n):
        L = L - np.log(np.exp(L).sum(1, keepdims=True))
        L = L - np.log(np.exp(L).sum(0, keepdims=True)) + np.log(M.shape[0] / M.shape[1])
    return L


def sink_cap(M, T, n):
    """Sinkhorn for an injective matching with spare candidates: rows sum to 1, columns are only scaled down when
    their sum exceeds 1 (each candidate holds at most one question)."""
    L = M / T
    L = L - L.max(1, keepdims=True)
    for _ in range(n):
        L = L - np.log(np.exp(L).sum(1, keepdims=True))
        c = np.log(np.exp(L).sum(0, keepdims=True))
        L = L - np.maximum(c, 0.0)
    return L


def assign(M):
    from scipy.optimize import linear_sum_assignment
    r, c = linear_sum_assignment(-M)
    R = M.copy()
    R[r, c] = 1e9
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--repeats', action='store_true', help='questions drawn with replacement (single games; a '
                    'candidate drawn j times gets its j-th held-out game), like a pool where candidates are asked again')
    a = ap.parse_args()
    from pid_combine import FP_ALPHA_RAW2, FP_W_RAW2
    from pid_fp import Index
    from pid_fp_raw import all2_tokens
    t0 = time.time()
    embs = style_embeddings(['style_st1_best', 'style_st2_best', 'style_st3_best'], False)
    res = collections.defaultdict(lambda: collections.defaultdict(list))
    for g in POOLS2:
        d = pd.read_csv('tests/player_identification_%s.csv' % CSV[g])
        ids = np.array(sorted(d['player_id'].astype(str).unique()))
        pos = {p: i for i, p in enumerate(ids)}
        player = d['player_id'].astype(str).map(pos).values
        colour = (d['color'].values == 'W').astype(int)
        toks = [all2_tokens(s, c) for s, c in zip(d['sgf_content'].values, d['color'].values)]
        for seed in [int(x) for x in a.seeds.split(',')]:
            refs, held, qc = split(player, seed)
            rows = [i for p in range(len(ids)) for i in refs[p]]
            index = Index([toks[i] for i in rows], [int(player[i]) for i in rows])
            # a mixed-size question set like the real pools: 100 queries each of size 1, 2, 3 (+100 more of size 1)
            sizes = np.repeat([1, 2, 3, 1], 100)
            qrows = [held[p][:q] for p, q in zip(qc, sizes)]
            truth = list(qc)
            if a.repeats:
                rr = np.random.default_rng(500 + seed)
                draw = rr.choice(len(ids), 400, replace=True)
                seen = collections.Counter()
                qrows, truth = [], []
                for p in draw:
                    j = seen[int(p)]
                    if j < len(held[int(p)]):
                        qrows.append([held[int(p)][j]])
                        truth.append(int(p))
                        seen[int(p)] += 1
                if seed == 0:
                    log('%s repeats: %d questions, %d distinct candidates' % (g, len(truth), len(set(truth))))
            F = zrow([index.score([toks[i] for i in r], FP_W_RAW2, FP_ALPHA_RAW2) for r in qrows])
            S = zrow(np.mean([style_scores(st['%s_cand' % g], colour, refs, qrows, 'base') for st in embs], 0))
            M = 0.4 * F + 0.6 * S
            V = {'plain': M, 'assign': assign(M), 'hub0.6_k10': hub(M, 10, 0.6), 'hub1.0_k10': hub(M, 10, 1.0)}
            for T in (0.15, 0.2, 0.3, 0.5):
                for n in (3, 10, 30):
                    V['sink%.2f_n%d' % (T, n)] = sink(M, T, n)
                    V['cap%.2f_n%d' % (T, n)] = sink_cap(M, T, n)
            V['hub0.6+cap0.30_n10'] = sink_cap(hub(M, 10, 0.6), 0.3, 10)
            V['hub0.6+assign'] = assign(hub(M, 10, 0.6))
            for name, R in V.items():
                res[name][g].append(decay_score(R, truth)[0])
            log('%s seed %d done (%.0f s)' % (g, seed, time.time() - t0))
    out = {k: {g: round(float(np.mean(v)), 4) for g, v in d.items()} for k, d in res.items()}
    for k in out:
        out[k]['avg'] = round(float(np.mean(list(out[k].values()))), 4)
    log('ranking: %s' % json.dumps({k: v['avg'] for k, v in sorted(out.items(), key=lambda kv: -kv[1]['avg'])}))
    log('done (%.0f s)' % (time.time() - t0))


if __name__ == '__main__':
    main()
