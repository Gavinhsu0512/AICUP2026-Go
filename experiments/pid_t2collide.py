"""Are test2 candidates asked more than once?  Collision counts of the top-1 picks (CPU, statistics only).

    <env python> tools/pid_t2collide.py
For the real pub2 / priv2 questions: the number of questions whose top-1 candidate (combined score, w 0.4, no
normalisation) is also the top-1 of another question, overall and among the most confident half / quarter.
The same counts in the pid_t2eval.py split, once with 400 distinct candidates (injective) and once with candidates
drawn with replacement (single-game questions, as many repeats as a random draw gives), so the real numbers can be
placed between the two.
"""
import collections
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'tools'))
from aicup_common import Logger  # noqa: E402
from pid_t2eval import CSV, POOLS2, split, style_embeddings, style_scores, zrow  # noqa: E402

log = Logger(os.path.join(HERE, 'logs', 'pid_t2collide.log'))


def collisions(M):
    top = M.argmax(1)
    srt = np.sort(M, 1)
    gap = srt[:, -1] - srt[:, -2]
    out = {}
    for name, frac in (('all', 1.0), ('conf50', 0.5), ('conf25', 0.25)):
        k = int(round(len(M) * frac))
        sel = np.argsort(-gap)[:k]
        cnt = collections.Counter(top[sel].tolist())
        out[name] = round(sum(c for c in cnt.values() if c > 1) / k, 3)
    return out


def main():
    from pid_combine import FP_ALPHA_RAW2, FP_W_RAW2, OUT, unit
    from pid_fp import Index
    from pid_fp_raw import all2_tokens
    embs = style_embeddings(['style_st1_best', 'style_st2_best', 'style_st3_best'], False)
    for g in POOLS2:
        with np.load(os.path.join(OUT, 'fp_scores_raw2_%s.npz' % g), allow_pickle=True) as f:
            F = f['S']
        Ss = []
        for st in embs:
            with np.load(os.path.join(HERE, 'se_feats', 'style_st1_best.npz')) as f:
                cp, qq = f['%s_cand_player' % g], f['%s_query_question' % g]
            ce, qe = st['%s_cand' % g], st['%s_query' % g]
            cent = np.array([unit(ce[cp == i].mean(0)) for i in range(cp.max() + 1)])
            Q = np.array([unit(qe[qq == i].mean(0)) for i in range(qq.max() + 1)])
            Ss.append(zrow(Q @ cent.T))
        M = 0.4 * zrow(F) + 0.6 * zrow(np.mean(Ss, 0))
        log('real %s: share of questions whose top-1 is shared: %s' % (g, json.dumps(collisions(M))))
    for g in POOLS2:
        d = pd.read_csv('tests/player_identification_%s.csv' % CSV[g])
        ids = np.array(sorted(d['player_id'].astype(str).unique()))
        pos = {p: i for i, p in enumerate(ids)}
        player = d['player_id'].astype(str).map(pos).values
        colour = (d['color'].values == 'W').astype(int)
        toks = [all2_tokens(s, c) for s, c in zip(d['sgf_content'].values, d['color'].values)]
        for seed in (0, 1):
            refs, held, qc = split(player, seed)
            rows = [i for p in range(len(ids)) for i in refs[p]]
            index = Index([toks[i] for i in rows], [int(player[i]) for i in rows])
            sizes = np.repeat([1, 2, 3, 3], 100)
            sets = {'injective_mixed': [held[p][:q] for p, q in zip(qc, sizes)], 'injective_q1': [held[p][:1] for p in qc]}
            rr = np.random.default_rng(500 + seed)
            seen, rep = collections.Counter(), []
            for p in rr.choice(len(ids), 400, replace=True):
                j = seen[int(p)]
                if j < 3:
                    rep.append([held[int(p)][j]])
                    seen[int(p)] += 1
            sets['repeats_q1'] = rep
            for name, qrows in sets.items():
                F = zrow([index.score([toks[i] for i in r], FP_W_RAW2, FP_ALPHA_RAW2) for r in qrows])
                S = zrow(np.mean([style_scores(st['%s_cand' % g], colour, refs, qrows, 'base') for st in embs], 0))
                M = 0.4 * F + 0.6 * S
                log('sim %s seed %d %s (%d questions): %s' % (g, seed, name, len(qrows), json.dumps(collisions(M))))
    log('done')


if __name__ == '__main__':
    main()
