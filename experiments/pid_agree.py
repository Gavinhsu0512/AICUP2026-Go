"""Label-free look at the gap between the local simulation and the real test pools (CPU, statistics only).

    <env python> tools/pid_agree.py
For the real pools: how often the fingerprint and the style ensemble pick the same top-1 candidate, and the score
margins of the combined score.  The same statistics are computed in a local simulation on the labelled public
candidate pool with the real query-size distribution (test: 80 references; test2: 10 references with 200 players of
the private pool added as distractors, 600 candidates as in the real test2 pools), where the accuracies are known too.
If the real pools agree much less than the simulation, the real queries are harder than the simulated ones.
"""
import collections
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
from pid_combine import FP_ALPHA_RAW2, FP_W_RAW2, OUT, fit_whitener, unit, z  # noqa: E402
from pid_fp import Index, assign_rank  # noqa: E402
from pid_fp_raw import all2_tokens  # noqa: E402

log = Logger(os.path.join(HERE, 'logs', 'pid_agree.log'))
STYLES = ('style_st1_best', 'style_st2_best', 'style_st3_best')
W = 0.4


def load_styles():
    sts = []
    for name in STYLES:
        with np.load(os.path.join(HERE, 'se_feats', name + '.npz')) as f:
            st = {k: f[k] for k in f.files}
        keys = [k for k in st if k.endswith(('_cand', '_query')) and not k.startswith('calib')]
        tf = fit_whitener(np.concatenate([st[k] for k in keys]).astype(np.float32), 128, 0.25)
        for k in keys:
            st[k] = tf(st[k].astype(np.float32))
        sts.append(st)
    return sts


def stats(F, S, truth=None, assign=False):
    """F, S: (n_q, n_c) fingerprint and style score matrices (raw); truth: true candidate index per query or None."""
    F, S = z(F), z(S)
    M = W * F + (1 - W) * S
    fa, sa, ma = F.argmax(1), S.argmax(1), M.argmax(1)
    srt = np.sort(M, 1)
    out = dict(n=len(F), agree_fp_st=float(np.mean(fa == sa)), agree_fp_comb=float(np.mean(fa == ma)),
               agree_st_comb=float(np.mean(sa == ma)), gap_comb=float(np.median(srt[:, -1] - srt[:, -2])),
               top_comb=float(np.median(srt[:, -1])), top_fp=float(np.median(F.max(1))), top_st=float(np.median(S.max(1))))
    if assign:
        aa = assign_rank(M).argmax(1)
        out['agree_comb_assign'] = float(np.mean(aa == ma))
        out['agree_fp_assign'] = float(np.mean(aa == fa))
        out['agree_st_assign'] = float(np.mean(aa == sa))
    if truth is not None:
        t = np.asarray(truth)
        out.update(acc_fp=float(np.mean(fa == t)), acc_st=float(np.mean(sa == t)), acc_comb=float(np.mean(ma == t)))
        if assign:
            out['acc_assign'] = float(np.mean(aa == t))
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}


def real(sts):
    sizes = {}
    for g in ('pub', 'priv', 'pub2', 'priv2'):
        with np.load(os.path.join(OUT, 'fp_scores_raw2_%s.npz' % g), allow_pickle=True) as f:
            F, qids = f['S'], f['qids']
        Ss = []
        for st in sts:
            ce, cp = st['%s_cand' % g], st['%s_cand_player' % g]
            cent = np.array([unit(ce[cp == i].mean(0)) for i in range(cp.max() + 1)])
            qe, qq = st['%s_query' % g], st['%s_query_question' % g]
            Q = np.array([unit(qe[qq == i].mean(0)) for i in range(len(qids))])
            Ss.append(z(Q @ cent.T))
        S = np.mean(Ss, 0)
        qq = sts[0]['%s_query_question' % g]
        sz = np.bincount(qq, minlength=len(qids))
        sizes[g] = sz
        log('real %s: query sizes %s' % (g, dict(sorted(collections.Counter(sz.tolist()).items()))))
        log('real %s: %s' % (g, stats(F, S, assign='2' not in g)))
        if '2' in g:
            for q in sorted(set(sz.tolist())):
                m = sz == q
                log('  real %s size %d: %s' % (g, q, stats(F[m], S[m])))
    return sizes


def local(sts, sizes, seed):
    d = pd.read_csv('tests/player_identification_candidates_public.csv')
    dp = pd.read_csv('tests/player_identification_candidates_private.csv')
    t0 = time.time()
    toks = [all2_tokens(s, c) for s, c in zip(d['sgf_content'].values, d['color'].values)]
    log('public candidate tokens (%.0f s)' % (time.time() - t0))
    rng = np.random.default_rng(seed)
    extra_players = rng.permutation(sorted(dp['player_id'].astype(str).unique()))[:200]
    keep = dp['player_id'].astype(str).isin(set(extra_players)).values
    dpx = dp[keep].reset_index(drop=True)
    toks_x = [all2_tokens(s, c) for s, c in zip(dpx['sgf_content'].values, dpx['color'].values)]
    emb_pub = [st['pub_cand'] for st in sts]
    emb_x = [st['priv_cand'][keep] for st in sts]
    log('private distractor tokens (%.0f s)' % (time.time() - t0))
    by = collections.defaultdict(list)
    for i, p in enumerate(d['player_id'].astype(str).values):
        by[p].append(i)
    byx = collections.defaultdict(list)
    for i, p in enumerate(dpx['player_id'].astype(str).values):
        byx[p].append(i)
    for name, n_ref, real_sz, distract in (('test', 80, sizes['pub'], False), ('test2', 10, sizes['pub2'], True)):
        ref_t, ref_p, refs, rest = [], [], {}, {}
        for p, idx in by.items():
            idx = list(rng.permutation(idx))
            refs[p], rest[p] = idx[:n_ref], idx[n_ref:]
            for i in refs[p]:
                ref_t.append(toks[i])
                ref_p.append(p)
        xrefs = {}
        if distract:
            for p, idx in byx.items():
                idx = list(rng.permutation(idx))[:n_ref]
                xrefs[p] = idx
                for i in idx:
                    ref_t.append(toks_x[i])
                    ref_p.append('x_' + p)
        index = Index(ref_t, ref_p)
        cents = []
        for e, ex in zip(emb_pub, emb_x):
            cent = np.zeros((len(index.players), e.shape[1]), np.float32)
            for p in refs:
                cent[index.pidx[p]] = unit(e[refs[p]].mean(0))
            for p in xrefs:
                cent[index.pidx['x_' + p]] = unit(ex[xrefs[p]].mean(0))
            cents.append(cent)
        F, Ss, truth, qs = [], [[] for _ in sts], [], []
        for p, idx in rest.items():
            q = int(min(rng.choice(real_sz), len(idx)))
            pick = rng.choice(idx, q, replace=False)
            F.append(index.score([toks[i] for i in pick], FP_W_RAW2, FP_ALPHA_RAW2))
            for j, (e, cent) in enumerate(zip(emb_pub, cents)):
                Ss[j].append(cent @ unit(e[pick].mean(0)))
            truth.append(index.pidx[p])
            qs.append(q)
        F = np.array(F)
        S = np.mean([z(np.array(x)) for x in Ss], 0)
        log('local %s seed %d (%d candidates, %d queries, mean size %.2f): %s' % (
            name, seed, F.shape[1], F.shape[0], np.mean(qs), stats(F, S, truth, assign=(name == 'test'))))
        if name == 'test2':
            qs = np.array(qs)
            for q in sorted(set(qs.tolist())):
                m = qs == q
                log('  local test2 size %d: %s' % (q, stats(F[m], S[m], np.array(truth)[m])))


def main():
    t0 = time.time()
    sts = load_styles()
    log('===== agreement check: styles %s, w %.2f (%.0f s) =====' % ('+'.join(STYLES), W, time.time() - t0))
    sizes = real(sts)
    for seed in (0, 1):
        local(sts, sizes, seed)
    log('done (%.0f s)' % (time.time() - t0))


if __name__ == '__main__':
    main()
