"""Tune the fingerprint token weights for the mixed-colour test2 setting (CPU).

    <env python> tools/pid_t2fp_tune.py [--rounds 2]
The weights in pid_combine.FP_W_RAW2 were tuned on black games only.  Here the objective is the pid_t2eval split
of the labelled pub2 candidates (seeds 0-2, queries of 1-3 games, 7 references, 600 candidates); priv2 (seeds 0-2)
is only used to check that the tuned weights carry over.  Token families: raw2 + raw3 + opponent-side tokens (new
types start at 0).  At the end the combined score with the style ensemble (w 0.3 / 0.4) is reported for the old and
the new weights on both pools.
"""
import argparse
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
from pid_t2eval import CSV, SIZES, decay_score, split, style_embeddings, style_scores, zrow  # noqa: E402

log = Logger(os.path.join(HERE, 'logs', 'pid_t2fp_tune.log'))
SEEDS = (0, 1, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rounds', type=int, default=2)
    a = ap.parse_args()
    from pid_combine import FP_ALPHA_RAW2, FP_W_RAW2
    from pid_fp import Index
    from pid_fp_raw import RAW3_TYPES, OPP_TYPES, all3_tokens, opp_tokens
    t0 = time.time()
    setups = {}
    for g in ('pub2', 'priv2'):
        d = pd.read_csv('tests/player_identification_%s.csv' % CSV[g])
        ids = np.array(sorted(d['player_id'].astype(str).unique()))
        pos = {p: i for i, p in enumerate(ids)}
        player = d['player_id'].astype(str).map(pos).values
        toks = [all3_tokens(s, c) | opp_tokens(s, c) for s, c in zip(d['sgf_content'].values, d['color'].values)]
        for s in SEEDS:
            refs, held, qc = split(player, s)
            rows = [i for p in range(len(ids)) for i in refs[p]]
            index = Index([toks[i] for i in rows], [int(player[i]) for i in rows])
            queries = [(q, [toks[i] for i in held[p][:q]], int(p)) for q in SIZES for p in qc]
            setups[(g, s)] = (index, queries, refs, held, qc, (d['color'].values == 'W').astype(int))
    log('===== fp tuning for test2: %d setups (%.0f s) =====' % (len(setups), time.time() - t0))

    def evaluate(w, alpha, pool):
        res = []
        for (g, s), (index, queries, *_rest) in setups.items():
            if g != pool:
                continue
            by_q = {}
            for q, qt, t in queries:
                qt2 = [{x for x in ts if w.get(x[0], 0) > 0} for ts in qt]
                by_q.setdefault(q, ([], []))
                by_q[q][0].append(index.score(qt2, w, alpha))
                by_q[q][1].append(t)
            res += [decay_score(np.array(F), T)[0] for F, T in by_q.values()]
        return round(float(np.mean(res)), 4)

    w0 = dict(FP_W_RAW2)
    for k in RAW3_TYPES + OPP_TYPES:
        w0.setdefault(k, 0.0)
    alpha0 = FP_ALPHA_RAW2
    w, alpha = dict(w0), alpha0
    best = evaluate(w, alpha, 'pub2')
    log('baseline: pub2 %.4f | priv2 %.4f' % (best, evaluate(w, alpha, 'priv2')))
    keys = list(w)
    for rnd in range(a.rounds):
        for k in keys:
            if w[k] == 0:
                vals = (0.1, 0.3, 0.8) if rnd == 0 else (0.15,)
            else:
                vals = (0.0, w[k] * 0.5, w[k] * 1.6)
            for v in vals:
                w2 = dict(w)
                w2[k] = round(v, 4)
                r = evaluate(w2, alpha, 'pub2')
                if r > best + 1e-4:
                    log('round %d: %s %.3f -> %.3f: pub2 %.4f (was %.4f)' % (rnd, k, w[k], v, r, best))
                    best, w = r, w2
        for a2 in (alpha * 0.5, alpha * 2):
            r = evaluate(w, a2, 'pub2')
            if r > best + 1e-4:
                log('round %d: alpha %.4f -> %.4f: pub2 %.4f' % (rnd, alpha, a2, r))
                best, alpha = r, a2
        log('after round %d (%.0f s): pub2 %.4f | priv2 %.4f | alpha %.4f | w %s' % (
            rnd, time.time() - t0, best, evaluate(w, alpha, 'priv2'), alpha, json.dumps({k: v for k, v in w.items() if v})))
    # combined with the style ensemble
    embs = style_embeddings(['style_st1_best', 'style_st2_best', 'style_st3_best'], False)
    for g in ('pub2', 'priv2'):
        out = {}
        for s in SEEDS:
            index, queries, refs, held, qc, colour = setups[(g, s)]
            for q in SIZES:
                qrows = [held[p][:q] for p in qc]
                S = zrow(np.mean([style_scores(st['%s_cand' % g], colour, refs, qrows, 'base') for st in embs], 0))
                qq = [x for x in queries if x[0] == q]
                for name, (ww, aa) in (('old', (w0, alpha0)), ('new', (w, alpha))):
                    F = zrow([index.score([{x for x in ts if ww.get(x[0], 0) > 0} for ts in qt], ww, aa) for _, qt, _ in qq])
                    T = [t for _, _, t in qq]
                    for cw in (0.3, 0.4, 0.5):
                        out.setdefault('%s_w%.1f' % (name, cw), []).append(decay_score(cw * F + (1 - cw) * S, T)[0])
                    out.setdefault('%s_fp' % name, []).append(decay_score(F, T)[0])
        log('%s combined: %s' % (g, json.dumps({k: round(float(np.mean(v)), 4) for k, v in out.items()})))
    log('FINAL alpha %.5f weights %s (%.0f s)' % (alpha, json.dumps(w), time.time() - t0))


if __name__ == '__main__':
    main()
