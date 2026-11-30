"""Style scoring by soft-max over the reference games instead of the centroid (CPU).

    <env python> tools/pid_set_eval.py --styles style_st1_best [--kappas 0,5,10,20,40]
ref-10 / test2-like setting of pid_combine.evaluate (same split), raw+raw2 fingerprints mixed at w = 0.4:
style score(query, candidate) = log mean_j exp(kappa * cos(query game mean, reference game j)) / kappa
(kappa = 0: cosine to the centroid as before).  -> logs/pid_set_eval.log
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
from pid_combine import FP_ALPHA_RAW2, FP_W_RAW2, WHITEN, fit_whitener, unit, z  # noqa: E402
from pid_fp import Index, comp_rank_score  # noqa: E402
from pid_fp_raw import all2_tokens  # noqa: E402

log = Logger(os.path.join(HERE, 'logs', 'pid_set_eval.log'))
OTHER = ('priv_cand', 'pub2_cand', 'priv2_cand', 'priv_query', 'pub2_query', 'priv2_query')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--styles', default='style_st1_best')
    ap.add_argument('--kappas', default='0,5,10,20,40')
    ap.add_argument('--w', type=float, default=0.4)
    a = ap.parse_args()
    t0 = time.time()
    d = pd.read_csv('tests/player_identification_candidates_public.csv')
    toks = [all2_tokens(s, c) for s, c in zip(d['sgf_content'].values, d['color'].values)]
    embs = []
    for name in a.styles.split(','):
        with np.load(os.path.join('se_feats', name + '.npz')) as f:
            other = np.concatenate([f[k] for k in OTHER]).astype(np.float32)
            embs.append(fit_whitener(other, 128, WHITEN['half'])(f['pub_cand'].astype(np.float32)))
    by = collections.defaultdict(list)
    for i, p in enumerate(d['player_id'].values):
        by[p].append(i)
    kappas = [float(k) for k in a.kappas.split(',')]
    res = collections.defaultdict(list)
    for seed in (0, 1):
        rng = np.random.default_rng(seed)
        ref_t, ref_p, rest, refs = [], [], {}, {}
        for p, idx in by.items():
            idx = list(rng.permutation(idx))
            ref_t += [toks[i] for i in idx[:10]]
            ref_p += [p] * 10
            refs[p] = idx[:10]
            rest[p] = idx[10:]
        index = Index(ref_t, ref_p)
        order = index.players
        R = [np.stack([e[refs[p]] for p in order]) for e in embs]          # (n_c, 10, dim) per style
        cents = [unit(r.mean(1)) for r in R]
        for q in (1, 2, 3, 5):
            F, Q, truth = [], [[] for _ in embs], []
            for p, idx in rest.items():
                pick = rng.choice(idx, q, replace=False)
                F.append(index.score([toks[i] for i in pick], FP_W_RAW2, FP_ALPHA_RAW2))
                for j, e in enumerate(embs):
                    Q[j].append(unit(e[pick].mean(0)))
                truth.append(index.pidx[p])
            F = z(F)
            for kappa in kappas:
                Ss = []
                for j in range(len(embs)):
                    Qj = np.array(Q[j])
                    if kappa == 0:
                        S = Qj @ cents[j].T
                    else:
                        C = np.einsum('qd,crd->qcr', Qj, R[j])                    # (n_q, n_c, 10)
                        m = C.max(-1, keepdims=True)
                        S = (m[..., 0] + np.log(np.exp(kappa * (C - m)).mean(-1)) / kappa)
                    Ss.append(z(S))
                M = a.w * F + (1 - a.w) * z(np.mean(Ss, 0))
                sc = float(np.mean([comp_rank_score(M[i], t)[0] for i, t in enumerate(truth)]))
                res[kappa].append(sc)
        log('seed %d done (%.0f s)' % (seed, time.time() - t0))
    for kappa in kappas:
        log('kappa %5.1f: test2 avg %.4f' % (kappa, np.mean(res[kappa])))


if __name__ == '__main__':
    main()
