"""Combine opening fingerprints (pid_fp.py) and style embeddings (style_infer.py) for player identification.

    <env python> tools/pid_combine.py --style style_st1_best --eval
    <env python> tools/pid_combine.py --style style_st1_best --predict --w 0.5 [--assign test]
Each score matrix is z-normalised per question over the candidates; combined = w * fp + (1 - w) * style.
--eval simulates queries on the labelled public candidate pool (80 references + queries of 5/10/15/20 games,
and 10 references + queries of 1/2/3/5 games), the same split as pid_fp.py --eval, and reports the score of
each weight.  --predict writes outputs/pid/submission_player_combo<...>.csv.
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
from pid_fp import Index, assign_rank, comp_rank_score, tokens  # noqa: E402

OUT = os.path.join(HERE, 'outputs', 'pid')
log = Logger(os.path.join(HERE, 'logs', 'pid_combine.log'))
FP_W = {'pre': 0.5, 'own': 1.0, 'cor': 0.3, 'pt': 0.8, 'rep': 0.3}      # tuned by pid_fp_tune.py (alpha 1/3)
FP_ALPHA = 1 / 3
FP_W_RAW = {'pre': 0.25, 'own': 0.5, 'cor': 0.6, 'pt': 0.4, 'rep': 0.15,      # with the raw tokens of pid_fp_raw.py
            'rown': 1.0, 'rpre': 0.15, 'rcor': 1.0, 'rpt': 0.3, 'hd': 1.0}       # (its --tune, 11/20)
FP_ALPHA_RAW = 1 / 12
FP_W_RAW2 = {'pre': 0.09, 'own': 0.75, 'cor': 0.6, 'pt': 0.36, 'rep': 0.135, 'rown': 1.0, 'rpre': 0.09,  # raw + raw2
             'rcor': 0.6, 'rpt': 0.27, 'hd': 2.25, 'rown6': 0.0, 'rpair': 0.15, 'rrep': 0.09, 'rcseq': 0.0,   # tokens
             'r1st': 1.0}                                                       # (pid_fp_raw.py --tune-raw2, 11/20)
FP_ALPHA_RAW2 = 1 / 12
WEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0)


def z(S):
    S = np.asarray(S, np.float64)
    return (S - S.mean(1, keepdims=True)) / np.maximum(S.std(1, keepdims=True), 1e-9)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def fit_whitener(E, dim=128, power=0.25):
    """PCA whitening of (normalised) game embeddings: centre, rotate, divide each component by eigenvalue**power
    (0.25 = 'half', 0.5 = full whitening).  The raw embeddings share a large common component (cosine ~0.92 between
    different players); removing it sharpens the identification a lot."""
    E = unit(np.asarray(E, np.float64))
    mu = E.mean(0)
    w, V = np.linalg.eigh(np.cov((E - mu).T))
    order = np.argsort(w)[::-1][:dim]
    W = V[:, order] / np.power(np.maximum(w[order], 1e-9), power)
    return lambda X: unit((unit(np.asarray(X, np.float64)) - mu) @ W)


def fit_lda(E, y, dim=128, shrink=0.1, mode='lda', power=0.5):
    """Supervised projection of the (normalised) game embeddings, fitted on labelled candidate games (classes =
    players): 'wccn' whitens the within-player scatter (Sw^-1/2); 'lda' then also rotates to the directions that
    separate players most (eigenvectors of Sw^-1/2 Sb Sw^-1/2) and keeps the first `dim`.  Sw is shrunk towards a
    multiple of the identity by `shrink`."""
    E = unit(np.asarray(E, np.float64))
    y = np.asarray(y)
    mu = E.mean(0)
    X = E - mu
    classes, inv = np.unique(y, return_inverse=True)
    cnt = np.bincount(inv)
    means = np.zeros((len(classes), X.shape[1]))
    np.add.at(means, inv, X)
    means /= cnt[:, None]
    Xw = X - means[inv]
    Sw = Xw.T @ Xw / len(X)
    Sw = (1 - shrink) * Sw + shrink * np.trace(Sw) / len(Sw) * np.eye(len(Sw))
    w, V = np.linalg.eigh(Sw)
    Wh = V / np.power(np.maximum(w, 1e-12), power)          # power 0.5: Sw^-1/2 (0.25: 'half' within-player whitening)
    if mode == 'wccn':
        P = Wh
    else:
        mw = means[cnt >= 2]
        Sb = np.cov(mw.T)
        wb, Vb = np.linalg.eigh(Wh.T @ Sb @ Wh)
        P = Wh @ Vb[:, np.argsort(wb)[::-1][:dim]]
    return lambda Z: unit((unit(np.asarray(Z, np.float64)) - mu) @ P)


WHITEN = {'none': None, 'half': 0.25, 'full': 0.5, 'lda': 'lda', 'wccn': 'wccn', 'self': 0.25}
LDA = dict(dim=128, shrink=0.1, power=0.5)


def labelled_pools(f, pools):
    """Concatenated candidate embeddings and globally unique player labels of the given pools."""
    E = np.concatenate([f['%s_cand' % g] for g in pools]).astype(np.float32)
    y = np.concatenate([f['%s_cand_player' % g].astype(np.int64) + 100000 * i for i, g in enumerate(pools)])
    return E, y


def evaluate(style_name, alpha=FP_ALPHA, seed=0, whiten='half', wdim=128, raw=False, raw2=False, toks=None):
    d = pd.read_csv('tests/player_identification_candidates_public.csv')
    tok_fn, fp_w = tokens, FP_W
    if raw2:
        from pid_fp_raw import all2_tokens
        tok_fn, fp_w, alpha = all2_tokens, FP_W_RAW2, FP_ALPHA_RAW2
    elif raw:
        from pid_fp_raw import all_tokens
        tok_fn, fp_w, alpha = all_tokens, FP_W_RAW, FP_ALPHA_RAW
    if toks is None:
        toks = [tok_fn(s, c) for s, c in zip(d['sgf_content'].values, d['color'].values)]
    embs = []
    for name in style_name.split(','):           # several style models: their z-scored similarities are averaged
        with np.load(os.path.join(HERE, 'se_feats', name + '.npz')) as f:
            emb = f['pub_cand'].astype(np.float32)
            if whiten == 'self':                 # half-whitening fitted on the evaluated pool itself (unsupervised)
                emb = fit_whitener(emb, wdim, 0.25)(emb)
            elif whiten in ('lda', 'wccn'):      # fitted on the labelled candidates of the other pools only
                E, y = labelled_pools(f, ('priv', 'pub2', 'priv2'))
                emb = fit_lda(E, y, LDA['dim'], LDA['shrink'], whiten, LDA['power'])(emb)
            elif WHITEN[whiten]:                 # fitted on the other pools only, so the evaluation stays honest
                other = np.concatenate([f[k] for k in ('priv_cand', 'pub2_cand', 'priv2_cand', 'priv_query', 'pub2_query',
                                                       'priv2_query')]).astype(np.float32)
                emb = fit_whitener(other, wdim, WHITEN[whiten])(emb)
        assert len(emb) == len(d)
        embs.append(emb)
    by = collections.defaultdict(list)
    for i, p in enumerate(d['player_id'].values):
        by[p].append(i)
    res = {}
    for n_ref, sizes in ((80, (5, 10, 15, 20)), (10, (1, 2, 3, 5))):
        rng = np.random.default_rng(seed)
        ref_t, ref_p, rest, refs = [], [], {}, {}
        for p, idx in by.items():
            idx = list(rng.permutation(idx))
            for i in idx[:n_ref]:
                ref_t.append(toks[i])
                ref_p.append(p)
            refs[p] = idx[:n_ref]
            rest[p] = idx[n_ref:]
        index = Index(ref_t, ref_p)
        cents = []
        for emb in embs:
            cent = np.zeros((len(index.players), emb.shape[1]))
            for p in index.players:
                cent[index.pidx[p]] = unit(emb[refs[p]].mean(0))
            cents.append(cent)
        for q in sizes:
            F, Sst, truth = [], [[] for _ in embs], []
            for p, idx in rest.items():
                if len(idx) < q:
                    continue
                pick = rng.choice(idx, q, replace=False)
                F.append(index.score([toks[i] for i in pick], fp_w, alpha))
                for j, (emb, cent) in enumerate(zip(embs, cents)):
                    Sst[j].append(cent @ unit(emb[pick].mean(0)))
                truth.append(index.pidx[p])
            F = z(F)
            Sst = z(np.mean([z(x) for x in Sst], 0))
            for w in WEIGHTS:
                M = w * F + (1 - w) * Sst
                for name, R in (('', M), ('+as', assign_rank(M))):
                    sc = [comp_rank_score(R[i], t)[0] for i, t in enumerate(truth)]
                    res.setdefault('w%.2f%s' % (w, name), {})['ref%d_q%d' % (n_ref, q)] = round(float(np.mean(sc)), 4)
    for k, v in res.items():
        v['test_avg'] = round(float(np.mean([v['ref80_q%d' % q] for q in (5, 10, 15, 20)])), 4)
        v['test2_avg'] = round(float(np.mean([v['ref10_q%d' % q] for q in (1, 2, 3, 5)])), 4)
    return res


def hub(M, k=10, beta=1.0):
    """CSLS-style hubness correction: subtract beta * (mean of each candidate's k best scores over the questions)."""
    k = min(k, M.shape[0])
    return M - beta * np.sort(M, 0)[-k:].mean(0)[None, :]


def sinkhorn(M, T=0.5, n=3):
    """Soft one-question-per-candidate normalisation for a pool with spare candidates (test2: 400 questions, 600
    candidates): P = exp(M / T), then n times rows to 1 and columns to n_q / n_c; returns log P.  On the labelled
    test2 candidates (pid_t2norm.py, one query per candidate) it adds +0.016 over no normalisation (hub0.6: +0.008)."""
    L = M / T
    L = L - L.max(1, keepdims=True)
    for _ in range(n):
        L = L - np.log(np.exp(L).sum(1, keepdims=True))
        L = L - np.log(np.exp(L).sum(0, keepdims=True)) + np.log(M.shape[0] / M.shape[1])
    return L


def predict(style_name, w, assign, whiten='half', wdim=128, fp_tag='', hub2=0.0, sink2=None, style_w=None, t2fit=False):
    os.makedirs(OUT, exist_ok=True)
    sts = []
    for name in style_name.split(','):
        with np.load(os.path.join(HERE, 'se_feats', name + '.npz')) as f:
            st = {k: f[k] for k in f.files}
        keys = [k for k in st if k.endswith(('_cand', '_query')) and not k.startswith('calib')]
        if t2fit and WHITEN[whiten]:
            # the test2 pools (half of the games White) get a whitening fitted on their own candidate games;
            # pid_t2tune.py --t2fit: +0.0045 on the mixed-colour test2 simulation
            tf2 = fit_whitener(np.concatenate([st['pub2_cand'], st['priv2_cand']]).astype(np.float32), wdim, WHITEN[whiten])
            k2 = [k for k in keys if k.startswith(('pub2_', 'priv2_'))]
            keys = [k for k in keys if k not in k2]
            for k in k2:
                st[k] = tf2(st[k].astype(np.float32))
        if whiten in ('lda', 'wccn'):
            E, y = labelled_pools(st, ('pub', 'priv', 'pub2', 'priv2'))
            tf = fit_lda(E, y, LDA['dim'], LDA['shrink'], whiten, LDA['power'])
        elif WHITEN[whiten] and keys:
            tf = fit_whitener(np.concatenate([st[k] for k in keys]).astype(np.float32), wdim, WHITEN[whiten])
        else:
            tf = None
        if tf is not None:
            for k in keys:
                st[k] = tf(st[k])
        sts.append(st)
    rows = []
    for g in ('pub', 'priv', 'pub2', 'priv2'):
        with np.load(os.path.join(OUT, 'fp_scores%s_%s.npz' % (fp_tag, g)), allow_pickle=True) as f:
            S, qids, players = f['S'], f['qids'], f['players']
        with np.load(os.path.join(HERE, 'se_data', 'pid_%s_cand.npz' % g), allow_pickle=True) as f:
            ids = f['ids']
        assert list(ids) == list(players), g
        Zs = []
        for st in sts:
            ce, cp = st['%s_cand' % g].astype(np.float32), st['%s_cand_player' % g]
            cent = np.array([unit(ce[cp == i].mean(0)) for i in range(len(ids))])
            qe, qq = st['%s_query' % g].astype(np.float32), st['%s_query_question' % g]
            Q = np.array([unit(qe[qq == i].mean(0)) for i in range(len(qids))])
            Zs.append(z(Q @ cent.T))
        M = w * z(S) + (1 - w) * z(np.average(Zs, axis=0, weights=style_w))
        if hub2 and '2' in g:
            M = hub(M, 10, hub2)
        if sink2 and '2' in g:
            M = sinkhorn(M, sink2[0], int(sink2[1]))
        if assign == 'all' or (assign == 'test' and '2' not in g):
            M = assign_rank(M)
        for i, q in enumerate(qids):
            top = np.argsort(-M[i], kind='stable')[:5]
            rows.append([q] + [ids[j] for j in top])
        log('%s: %d questions combined' % (g, len(qids)))
    sub = pd.DataFrame(rows, columns=['question_id', 'top_1', 'top_2', 'top_3', 'top_4', 'top_5'])
    tag = '' if style_name == 'style_st1_best' else '_' + '+'.join(n.replace('style_', '').replace('_best', '') for n in style_name.split(','))
    if style_w:
        tag += '_sw' + '-'.join('%g' % x for x in style_w)
    if t2fit:
        tag += '_t2fit'
    name = 'submission_player_combo%s%s_w%.2f%s_%s%s.csv' % (fp_tag, tag, w, '_assign' + assign if assign else '', whiten,
                                                           ('_hub%.1f' % hub2 if hub2 else '') +
                                                           ('_sink%.2fn%d' % (sink2[0], sink2[1]) if sink2 else ''))
    sub.to_csv(os.path.join(OUT, name), index=False)
    log('written outputs/pid/%s (%d rows)' % (name, len(sub)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--style', required=True)
    ap.add_argument('--eval', action='store_true')
    ap.add_argument('--predict', action='store_true')
    ap.add_argument('--w', type=float, default=0.5)
    ap.add_argument('--assign', default='', choices=['', 'test', 'all'])
    ap.add_argument('--whiten', default='half', choices=list(WHITEN))
    ap.add_argument('--lda-dim', type=int, default=128)
    ap.add_argument('--lda-shrink', type=float, default=0.1)
    ap.add_argument('--lda-power', type=float, default=0.5)
    ap.add_argument('--wdim', type=int, default=128)
    ap.add_argument('--seed', type=int, default=0, help='eval: split of the candidate games (0 = the tuning split)')
    ap.add_argument('--hub2', type=float, default=0.0, help='hubness correction strength on the test2 pools')
    ap.add_argument('--sink2', default='', help='T,n: Sinkhorn normalisation on the test2 pools (e.g. 0.5,3)')
    ap.add_argument('--style-w', default='', help='weights of the --style embeddings (comma list), default equal')
    ap.add_argument('--t2fit', action='store_true', help='whitening of the test2 pools fitted on their candidates only')
    ap.add_argument('--raw-fp', action='store_true', help='fingerprints with the raw tokens (eval: tokens; predict: '
                    'outputs/pid/fp_scores_raw_<g>.npz from pid_fp.py --raw --predict)')
    ap.add_argument('--raw2-fp', action='store_true', help='raw + raw2 tokens (fp_scores_raw2_<g>.npz)')
    a = ap.parse_args()
    LDA.update(dim=a.lda_dim, shrink=a.lda_shrink, power=a.lda_power)
    t0 = time.time()
    if a.eval:
        res = evaluate(a.style, seed=a.seed, whiten=a.whiten, wdim=a.wdim, raw=a.raw_fp, raw2=a.raw2_fp)
        best = max(res, key=lambda k: res[k]['test_avg'] + res[k]['test2_avg'])
        log('EVAL %s%s seed %d: %s' % (a.style, ' (raw2 fp)' if a.raw2_fp else (' (raw fp)' if a.raw_fp else ''), a.seed, json.dumps(res)))
        log('best overall %s: %s (%.0f s)' % (best, res[best], time.time() - t0))
    if a.predict:
        predict(a.style, a.w, a.assign, a.whiten, a.wdim, '_raw2' if a.raw2_fp else ('_raw' if a.raw_fp else ''), a.hub2,
                [float(x) for x in a.sink2.split(',')] if a.sink2 else None,
                [float(x) for x in a.style_w.split(',')] if a.style_w else None, a.t2fit)


if __name__ == '__main__':
    main()
