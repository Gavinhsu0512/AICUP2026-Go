"""More scoring variants for the mixed-colour test2 setting (CPU), on the pid_t2eval.py split.

    <env python> tools/pid_t2more.py [--seeds 0,1,2]
  set<tau>  style similarity = mean over the query games of tau * logsumexp(cos(query game, reference game) / tau)
            over the candidate's references (a soft maximum instead of the centroid), z-scored per query
  hub<b>    CSLS-style correction of the combined score (subtract b * mean of the 10 best scores of each candidate
            over the questions) -- note the split has one query per candidate, the real pools have repeats
  w by size the fingerprint weight per query size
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

log = Logger(os.path.join(HERE, 'logs', 'pid_t2more.log'))


def set_scores(emb, refs, qrows, tau):
    n = len(refs)
    R = np.array([refs[p] for p in range(n)])          # every candidate has the same number of references
    E = emb[R.reshape(-1)]
    S = np.zeros((len(qrows), n))
    for qi, rows in enumerate(qrows):
        C = (emb[rows] @ E.T).reshape(len(rows), n, R.shape[1]) / tau
        m = C.max(2, keepdims=True)
        S[qi] = (tau * (m[..., 0] + np.log(np.exp(C - m).sum(2)))).mean(0)
    return zrow(S)


def hub(M, k=10, beta=1.0):
    k = min(k, M.shape[0])
    return M - beta * np.sort(M, 0)[-k:].mean(0)[None, :]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--styles', default='style_st1_best,style_st2_best,style_st3_best')
    a = ap.parse_args()
    from pid_combine import FP_ALPHA_RAW2, FP_W_RAW2
    from pid_fp import Index
    from pid_fp_raw import all2_tokens
    t0 = time.time()
    embs = style_embeddings(a.styles.split(','), False)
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
            for q in SIZES:
                qrows = [held[p][:q] for p in qc]
                truth = list(qc)
                F = zrow([index.score([toks[i] for i in r], FP_W_RAW2, FP_ALPHA_RAW2) for r in qrows])
                S = {'cent': zrow(np.mean([style_scores(st['%s_cand' % g], colour, refs, qrows, 'base') for st in embs], 0))}
                for tau in (0.05, 0.1, 0.2):
                    S['set%.2f' % tau] = zrow(np.mean([set_scores(st['%s_cand' % g], refs, qrows, tau) for st in embs], 0))
                S['cent+set0.10'] = zrow(S['cent'] + S['set0.10'])
                key = '%s_q%d' % (g, q)
                for sk, Sm in S.items():
                    res['st_' + sk][key].append(decay_score(Sm, truth)[0])
                    for w in (0.2, 0.3, 0.4, 0.5):
                        M = w * F + (1 - w) * Sm
                        res['w%.1f_%s' % (w, sk)][key].append(decay_score(M, truth)[0])
                        if sk == 'cent':
                            for b in (0.3, 0.6, 1.0):
                                res['w%.1f_cent_hub%.1f' % (w, b)][key].append(decay_score(hub(M, 10, b), truth)[0])
            log('%s seed %d done (%.0f s)' % (g, seed, time.time() - t0))
    summary = {}
    for k, v in res.items():
        per = {kk: round(float(np.mean(vv)), 4) for kk, vv in v.items()}
        per['avg'] = round(float(np.mean(list(per.values()))), 4)
        summary[k] = per
    top = sorted(summary.items(), key=lambda kv: -kv[1]['avg'])
    log('ranking: %s' % json.dumps({k: v['avg'] for k, v in top}))
    for k, v in top[:6]:
        log('  %s: %s' % (k, json.dumps(v)))
    # best fingerprint weight per query size (chosen on pub2, checked on priv2)
    for q in SIZES:
        cand = {w: (summary['w%.1f_cent' % w]['pub2_q%d' % q], summary['w%.1f_cent' % w]['priv2_q%d' % q]) for w in (0.2, 0.3, 0.4, 0.5)}
        log('size %d: w -> (pub2, priv2) %s' % (q, json.dumps(cand)))
    log('done (%.0f s)' % (time.time() - t0))


if __name__ == '__main__':
    main()
