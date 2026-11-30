"""Supervised projections of the style embeddings for the mixed-colour test2 setting (CPU).

    <env python> tools/pid_t2proj.py [--seeds 0,1] [--styles ...]
Same split and score as pid_t2eval.py.  The projection is fitted on labelled candidate games with mixed colours:
the other test2 pool's candidates plus the references of the evaluated pool (never its held-out query games), as
the final prediction would use all candidate games of both test2 pools.  'wccn' whitens the within-player scatter
(which also contains the black/white difference of the same player), 'lda<d>' keeps the d most discriminative
directions.  Compared with the current half PCA-whitening.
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
from pid_t2eval import CSV, POOLS2, SIZES, decay_score, split, style_scores, zrow  # noqa: E402

log = Logger(os.path.join(HERE, 'logs', 'pid_t2proj.log'))
PROJ = {'half': None,
        'wccn': dict(mode='wccn', dim=128, shrink=0.1, power=0.5),
        'wccn_h': dict(mode='wccn', dim=128, shrink=0.1, power=0.25),
        'wccn_s3': dict(mode='wccn', dim=128, shrink=0.3, power=0.5),
        'lda96': dict(mode='lda', dim=96, shrink=0.1, power=0.5),
        'lda64': dict(mode='lda', dim=64, shrink=0.1, power=0.5),
        'lda64_s3': dict(mode='lda', dim=64, shrink=0.3, power=0.5)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='0,1')
    ap.add_argument('--styles', default='style_st1_best,style_st2_best,style_st3_best')
    ap.add_argument('--black', action='store_true', help='also fit on the black test-pool candidates')
    a = ap.parse_args()
    from pid_combine import FP_ALPHA_RAW2, FP_W_RAW2, fit_lda, fit_whitener
    from pid_fp import Index
    from pid_fp_raw import all2_tokens
    t0 = time.time()
    names = a.styles.split(',')
    raw = []
    for name in names:
        with np.load(os.path.join(HERE, 'se_feats', name + '.npz')) as f:
            raw.append({k: f[k].astype(np.float32) for k in f.files if k.endswith(('_cand', '_query', '_player'))
                        and not k.startswith('calib')})
    half = []
    for st in raw:
        keys = [k for k in st if k.endswith(('_cand', '_query'))]
        half.append(fit_whitener(np.concatenate([st[k] for k in keys]), 128, 0.25))
    data = {}
    for g in POOLS2:
        d = pd.read_csv('tests/player_identification_%s.csv' % CSV[g])
        ids = np.array(sorted(d['player_id'].astype(str).unique()))
        pos = {p: i for i, p in enumerate(ids)}
        data[g] = dict(player=d['player_id'].astype(str).map(pos).values, colour=(d['color'].values == 'W').astype(int),
                       toks=[all2_tokens(s, c) for s, c in zip(d['sgf_content'].values, d['color'].values)])
    log('===== projections for test2, styles %s, black pools in fit: %s (%.0f s) =====' % (a.styles, a.black, time.time() - t0))
    tot = collections.defaultdict(list)
    for seed in [int(x) for x in a.seeds.split(',')]:
        res = {}
        for g in POOLS2:
            other = [p for p in POOLS2 if p != g][0]
            D = data[g]
            player, colour, toks = D['player'], D['colour'], D['toks']
            refs, held, qc = split(player, seed)
            n = len(refs)
            ref_rows = np.array(sorted(i for p in range(n) for i in refs[p]))
            index = Index([toks[i] for i in ref_rows], [int(player[i]) for i in ref_rows])
            projected = {}
            for pname, cfg in PROJ.items():
                embs = []
                for st, hw in zip(raw, half):
                    if cfg is None:
                        embs.append(hw(st['%s_cand' % g]))
                        continue
                    E = [st['%s_cand' % other], st['%s_cand' % g][ref_rows]]
                    y = [st['%s_cand_player' % other].astype(np.int64) + 10 ** 6, player[ref_rows].astype(np.int64)]
                    if a.black:
                        for j, bp in enumerate(('pub', 'priv')):
                            E.append(st['%s_cand' % bp])
                            y.append(st['%s_cand_player' % bp].astype(np.int64) + (j + 2) * 10 ** 6)
                    tf = fit_lda(np.concatenate(E), np.concatenate(y), cfg['dim'], cfg['shrink'], cfg['mode'], cfg['power'])
                    embs.append(tf(st['%s_cand' % g]))
                projected[pname] = embs
            for q in SIZES:
                qrows = [held[p][:q] for p in qc]
                truth = list(qc)
                F = zrow([index.score([toks[i] for i in r], FP_W_RAW2, FP_ALPHA_RAW2) for r in qrows])
                for pname, embs in projected.items():
                    S = zrow(np.mean([style_scores(e, colour, refs, qrows, 'base') for e in embs], 0))
                    res.setdefault('st_' + pname, {})['%s_q%d' % (g, q)] = decay_score(S, truth)[0]
                    for w in (0.2, 0.3, 0.4):
                        res.setdefault('w%.1f_%s' % (w, pname), {})['%s_q%d' % (g, q)] = decay_score(w * F + (1 - w) * S, truth)[0]
            log('seed %d %s done (%.0f s)' % (seed, g, time.time() - t0))
        for k, v in res.items():
            v['avg'] = round(float(np.mean(list(v.values()))), 4)
            tot[k].append(v['avg'])
        log('seed %d: %s' % (seed, json.dumps({k: v['avg'] for k, v in sorted(res.items(), key=lambda kv: -kv[1]['avg'])})))
    mean = sorted(((k, round(float(np.mean(v)), 4)) for k, v in tot.items()), key=lambda kv: -kv[1])
    log('MEAN: %s' % json.dumps(dict(mean)))
    log('done (%.0f s)' % (time.time() - t0))


if __name__ == '__main__':
    main()
