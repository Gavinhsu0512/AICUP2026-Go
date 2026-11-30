"""Realistic test2 evaluation on the labelled test2 candidate pools (CPU).

    <env python> tools/pid_t2eval.py [--seeds 0,1] [--styles style_st1_best,...]
The test pools and the public candidate pool hold black games only, but in the test2 pools about half of the
candidate games and of the question games have the player as White, so the earlier local test2 simulation (black
games of the public candidate pool) was far too optimistic.  Here the labelled candidates of pub2 / priv2 (600
players x 10 games, mixed colours) are split per seed: 3 games of every candidate are held out, the other 7 are the
references; 400 random candidates give one query each of their first q held-out games (q = 1, 2, 3).
Scored like the competition (top-5, e^-(r-1)).  Methods:
  fp:   base   = current raw2 fingerprint index (pid_combine)
        col    = per-colour indexes: a query game of colour c is scored only against the references of colour c,
                 per game z-scored over the candidates that have such references (others 0), summed over games
        mix    = base + col (z-scores averaged)
  style (ensemble of nets, half-whitened):
        base   = centroid of all references vs mean of the query games
        cen    = per-colour mean-centring of every embedding before whitening
        col    = per game: same-colour centroid (candidates without one fall back to the all-reference centroid),
                 z-scored per game, averaged over the query games
        cencol = both
split() is shared with style_tta.py (--mode t2eval) so test-time adaptation can be evaluated on the same split.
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

log = Logger(os.path.join(HERE, 'logs', 'pid_t2eval.log'))
POOLS2 = ('pub2', 'priv2')
CSV = {'pub2': 'candidates2_public', 'priv2': 'candidates2_private'}
N_HELD, N_Q, SIZES = 3, 400, (1, 2, 3)


def split(player, seed, n_held=N_HELD, n_q=N_Q):
    """player: candidate index per game row.  Returns (refs: dict cand -> rows, held: dict cand -> rows (ordered),
    query candidates (array of n_q candidate indices))."""
    rng = np.random.default_rng(1000 + seed)
    by = collections.defaultdict(list)
    for i, p in enumerate(player):
        by[int(p)].append(i)
    refs, held = {}, {}
    for p in sorted(by):
        idx = list(rng.permutation(by[p]))
        held[p], refs[p] = idx[:n_held], idx[n_held:]
    qc = rng.permutation(sorted(by))[:n_q]
    return refs, held, qc


def zrow(S, mask=None):
    """z-score each row; with mask (bool, same shape) only over the masked entries, the others become 0."""
    S = np.asarray(S, np.float64)
    if mask is None:
        return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)
    m = mask.astype(np.float64)
    n = np.maximum(m.sum(1, keepdims=True), 1)
    mu = (S * m).sum(1, keepdims=True) / n
    sd = np.sqrt((((S - mu) ** 2) * m).sum(1, keepdims=True) / n)
    return np.where(mask, (S - mu) / (sd + 1e-9), 0.0)


def decay_score(M, truth):
    from pid_fp import comp_rank_score
    sc = [comp_rank_score(M[i], t) for i, t in enumerate(truth)]
    return round(float(np.mean([s for s, _ in sc])), 4), round(float(np.mean([h for _, h in sc])), 4)


class ColourIndex:
    """One fingerprint index per colour over a fixed candidate list."""

    def __init__(self, toks, player, colour, rows, n_cand):
        from pid_fp import Index
        self.n = n_cand
        self.parts = {}
        for c in (0, 1):
            sel = [i for i in rows if colour[i] == c]
            ind = Index([toks[i] for i in sel], [int(player[i]) for i in sel])
            pos = np.array(ind.players, int)
            has = np.zeros(n_cand, bool)
            has[pos] = True
            self.parts[c] = (ind, pos, has)

    def game(self, tok, c, w, alpha):
        ind, pos, has = self.parts[c]
        s = np.zeros(self.n)
        s[pos] = ind.score([tok], w, alpha)
        return s, has


def style_embeddings(names, centre, fit_keys=None):
    """Half-whitened embeddings of every pool (dict key -> array) per style net; optional per-colour centring."""
    from pid_combine import fit_whitener
    who = {}
    for g in ('pub', 'priv', 'pub2', 'priv2'):
        for part in ('cand', 'query'):
            with np.load(os.path.join(HERE, 'se_data', 'pid_%s_%s.npz' % (g, part)), allow_pickle=True) as f:
                who['%s_%s' % (g, part)] = f['who'].astype(int)
    out = []
    for name in names:
        with np.load(os.path.join(HERE, 'se_feats', name + '.npz')) as f:
            st = {k: f[k] for k in f.files}
        keys = [k for k in st if k.endswith(('_cand', '_query')) and not k.startswith('calib')]
        if fit_keys:
            keys = [k for k in keys if k in fit_keys]
        E = {k: st[k].astype(np.float32) for k in keys}
        E = {k: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9) for k, v in E.items()}
        if centre:
            allE = np.concatenate([E[k] for k in keys])
            allW = np.concatenate([who[k] for k in keys])
            mu = {c: allE[allW == c].mean(0) for c in (0, 1)}
            for k in keys:
                E[k] = E[k] - np.where(who[k][:, None] == 1, mu[1][None], mu[0][None])
        tf = fit_whitener(np.concatenate([E[k] for k in keys]), 128, 0.25)
        out.append({k: tf(v) for k, v in E.items()})
    return out


def unit(x):
    return x / max(np.linalg.norm(x), 1e-9)


def style_scores(emb, colour, refs, qrows, mode):
    """emb: embeddings of the pool's candidate games; qrows: list of row lists (query games).  -> (n_q, n_cand)."""
    n = len(refs)
    cent = np.array([unit(emb[refs[p]].mean(0)) for p in range(n)])
    if mode == 'base':
        Q = np.array([unit(emb[r].mean(0)) for r in qrows])
        return zrow(Q @ cent.T)
    cc, has = {}, {}
    for c in (0, 1):
        cc[c] = np.zeros_like(cent)
        has[c] = np.zeros(n, bool)
        for p in range(n):
            rr = [i for i in refs[p] if colour[i] == c]
            if rr:
                cc[c][p] = unit(emb[rr].mean(0))
                has[c][p] = True
    S = np.zeros((len(qrows), n))
    for qi, rows in enumerate(qrows):
        acc = np.zeros(n)
        for i in rows:
            c = colour[i]
            sims = np.where(has[c], cc[c] @ emb[i], cent @ emb[i])
            acc += zrow(sims[None])[0]
        S[qi] = acc / len(rows)
    return zrow(S)


def run(seed, names, fp_w, fp_alpha, toks_cache, fit_keys=None):
    from pid_combine import FP_ALPHA_RAW2, FP_W_RAW2
    from pid_fp import Index
    res = {}
    embs = {m: style_embeddings(names, m, fit_keys) for m in (False, True)}
    for g in POOLS2:
        d = pd.read_csv('tests/player_identification_%s.csv' % CSV[g], usecols=['player_id', 'color'])
        ids = np.array(sorted(d['player_id'].astype(str).unique()))
        pos = {p: i for i, p in enumerate(ids)}
        player = d['player_id'].astype(str).map(pos).values
        colour = (d['color'].values == 'W').astype(int)
        toks = toks_cache[g]
        refs, held, qc = split(player, seed)
        n = len(ids)
        all_ref_rows = [i for p in range(n) for i in refs[p]]
        base_index = Index([toks[i] for i in all_ref_rows], [int(player[i]) for i in all_ref_rows])
        assert base_index.players == list(range(n))
        cidx = ColourIndex(toks, player, colour, all_ref_rows, n)
        for q in SIZES:
            qrows = [held[p][:q] for p in qc]
            truth = list(qc)
            ncol = collections.Counter(int(colour[i]) for r in qrows for i in r)
            F = {'base': zrow([base_index.score([toks[i] for i in r], FP_W_RAW2, FP_ALPHA_RAW2) for r in qrows])}
            Fc = []
            for r in qrows:
                acc = np.zeros(n)
                for i in r:
                    s, has = cidx.game(toks[i], colour[i], FP_W_RAW2, FP_ALPHA_RAW2)
                    acc += zrow(s[None], has[None])[0]
                Fc.append(acc)
            F['col'] = zrow(Fc)
            F['mix'] = zrow(F['base'] + F['col'])
            S = {}
            for mode, cen in (('base', False), ('cen', True), ('col', False), ('cencol', True)):
                parts = []
                for st in embs[cen]:
                    parts.append(style_scores(st['%s_cand' % g], colour, refs, qrows,
                                              'base' if mode in ('base', 'cen') else 'col'))
                S[mode] = zrow(np.mean(parts, 0))
            for fk, Fm in F.items():
                res.setdefault('fp_%s' % fk, {})['%s_q%d' % (g, q)] = decay_score(Fm, truth)[0]
            for sk, Sm in S.items():
                res.setdefault('st_%s' % sk, {})['%s_q%d' % (g, q)] = decay_score(Sm, truth)[0]
            for fk in F:
                for sk in S:
                    for w in (0.2, 0.3, 0.4, 0.5):
                        M = w * F[fk] + (1 - w) * S[sk]
                        res.setdefault('w%.1f_fp_%s+st_%s' % (w, fk, sk), {})['%s_q%d' % (g, q)] = decay_score(M, truth)[0]
            log('seed %d %s q%d done (%d query games: %d black, %d white)' % (seed, g, q, sum(ncol.values()), ncol[0], ncol[1]))
    for k, v in res.items():
        v['avg'] = round(float(np.mean([x for kk, x in v.items() if kk != 'avg'])), 4)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default='0,1')
    ap.add_argument('--styles', default='style_st1_best,style_st2_best,style_st3_best')
    ap.add_argument('--t2fit', action='store_true', help='fit the whitening on the pub2 / priv2 candidates only '
                    '(for comparing with test-time adapted embeddings, which exist for those pools only)')
    a = ap.parse_args()
    t0 = time.time()
    from pid_fp_raw import all2_tokens
    toks_cache = {}
    for g in POOLS2:
        d = pd.read_csv('tests/player_identification_%s.csv' % CSV[g], usecols=['sgf_content', 'color'])
        toks_cache[g] = [all2_tokens(s, c) for s, c in zip(d['sgf_content'].values, d['color'].values)]
    log('===== test2 evaluation on the labelled test2 candidates (mixed colours), styles %s; tokens %.0f s =====' % (
        a.styles, time.time() - t0))
    names = a.styles.split(',')
    allres = []
    for s in [int(x) for x in a.seeds.split(',')]:
        r = run(s, names, None, None, toks_cache, ('pub2_cand', 'priv2_cand') if a.t2fit else None)
        allres.append(r)
        log('seed %d: %s' % (s, json.dumps({k: v['avg'] for k, v in sorted(r.items(), key=lambda kv: -kv[1]['avg'])})))
    keys = allres[0].keys()
    mean = {k: round(float(np.mean([r[k]['avg'] for r in allres])), 4) for k in keys}
    top = sorted(mean.items(), key=lambda kv: -kv[1])
    log('MEAN over seeds (top 25): %s' % json.dumps(dict(top[:25])))
    for k in ('fp_base', 'fp_col', 'fp_mix', 'st_base', 'st_cen', 'st_col', 'st_cencol', 'w0.4_fp_base+st_base'):
        log('  %s: %s | per pool/size %s' % (k, mean[k], json.dumps(allres[0][k])))
    log('done (%.0f s)' % (time.time() - t0))


if __name__ == '__main__':
    main()
