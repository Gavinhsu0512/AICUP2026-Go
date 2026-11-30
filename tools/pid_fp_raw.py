"""Orientation-specific fingerprint tokens (CPU).  pid_fp.tokens() makes every token canonical over the 8 board
symmetries, so a habit like "always opens on the same corner point" is lost; these tokens keep the raw coordinates
(the server shows every game in the same orientation):
  rown  the player's own first 1..4 moves, raw
  rpre  whole-board prefixes of 1..6 moves, raw (mine / opponent's marked)
  rcor  the corner (quadrant) sequence of the player's first 1..4 moves
  rpt   the player's raw move points in the first 40 moves (by 20-move phase)
  hd    the handicap property of the game
    <env python> tools/pid_fp_raw.py --tune    -> logs/pid_fp_raw.log (coordinate search on the labelled public
                                                  candidate pool, both scenarios, as pid_fp_tune.py)
"""
import argparse
import collections
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'tools'))
from aicup_common import Logger  # noqa: E402
from pid_fp import Index, comp_rank_score, parse, tokens  # noqa: E402

log = Logger(os.path.join(HERE, 'logs', 'pid_fp_raw.log'))
HD_RE = re.compile(r'HD\[(\d+)\]')
RAW_TYPES = ('rown', 'rpre', 'rcor', 'rpt', 'hd')
BASE_W = {'pre': 0.5, 'own': 1.0, 'cor': 0.3, 'pt': 0.8, 'rep': 0.3}


def raw_tokens(sgf, color, n_own=4, n_pre=6, pt_moves=40):
    mv = parse(sgf)
    me = 0 if color == 'B' else 1
    out = set()
    own = [(x, y) for c, x, y in mv if c == me][:n_own]
    for L in range(1, len(own) + 1):
        out.add(('rown', me, tuple(own[:L])))
    head = [(int(c == me), x, y) for c, x, y in mv[:n_pre]]
    for L in range(1, len(head) + 1):
        out.add(('rpre', me, tuple(head[:L])))
    quad = [(x > 9) + 2 * (y > 9) if (x != 9 and y != 9) else 4 for x, y in own]
    for L in range(1, len(quad) + 1):
        out.add(('rcor', me, tuple(quad[:L])))
    for i, (c, x, y) in enumerate(mv[:pt_moves]):
        if c == me:
            out.add(('rpt', x, y, i // 20))
    m = HD_RE.search(str(sgf))
    out.add(('hd', int(m.group(1)) if m else 0))
    return out


def all_tokens(sgf, color):
    return tokens(sgf, color) | raw_tokens(sgf, color)


RAW2_TYPES = ('rown6', 'rpair', 'rrep', 'rcseq', 'r1st')


def raw2_tokens(sgf, color, pair_moves=30, cseq_moves=60):
    """More orientation-specific tokens: own moves 5-6 (raw), (opponent's previous move, my move) pairs, raw reply
    offsets, raw per-corner sequences, and my first point in each quadrant."""
    mv = parse(sgf)
    me = 0 if color == 'B' else 1
    out = set()
    own = [(x, y) for c, x, y in mv if c == me][:6]
    for L in (5, 6):
        if len(own) >= L:
            out.add(('rown6', me, tuple(own[:L])))
    prev = None
    for i, (c, x, y) in enumerate(mv[:pair_moves]):
        if c == me and prev is not None:
            out.add(('rpair', prev, (x, y)))
            dx, dy = x - prev[0], y - prev[1]
            if abs(dx) <= 3 and abs(dy) <= 3:
                out.add(('rrep', dx, dy, (prev[0] > 9) + 2 * (prev[1] > 9)))
        prev = (x, y)
    seqs = {0: [], 1: [], 2: [], 3: []}
    for c, x, y in mv[:cseq_moves]:
        if x == 9 or y == 9:
            continue
        seqs[(x > 9) + 2 * (y > 9)].append((int(c == me), x, y))
    for k, sq in seqs.items():
        for L in range(2, min(5, len(sq)) + 1):
            out.add(('rcseq', k, tuple(sq[:L])))
    first = {}
    for c, x, y in mv[:cseq_moves]:
        if c == me and x != 9 and y != 9:
            first.setdefault((x > 9) + 2 * (y > 9), (x, y))
    for k, pt in first.items():
        out.add(('r1st', k, pt))
    return out


def all2_tokens(sgf, color):
    return all_tokens(sgf, color) | raw2_tokens(sgf, color)


RAW3_TYPES = ('rown12', 'rself', 'rpair60', 'rlate', 'rlen')


def raw3_tokens(sgf, color):
    """Third raw family: my moves 7-12 (raw, as single points with their order bucket), the raw offset of my move
    from my own previous move (first 40 plies), (opponent move, my answer) pairs in plies 30-60, my raw points in
    plies 40-100 (coarse 3x3 cells), and the game length bucket."""
    mv = parse(sgf)
    me = 0 if color == 'B' else 1
    out = set()
    own = [(i, x, y) for i, (c, x, y) in enumerate(mv) if c == me]
    for j, (i, x, y) in enumerate(own[6:12]):
        out.add(('rown12', 6 + j // 3, x, y))
    for (i0, x0, y0), (i1, x1, y1) in zip(own, own[1:]):
        if i1 >= 40:
            break
        dx, dy = x1 - x0, y1 - y0
        if abs(dx) <= 4 and abs(dy) <= 4:
            out.add(('rself', dx, dy, (x0 > 9) + 2 * (y0 > 9)))
    prev = None
    for i, (c, x, y) in enumerate(mv[:60]):
        if c == me and prev is not None and i >= 30:
            out.add(('rpair60', prev, (x, y)))
        prev = (x, y)
    for i, (c, x, y) in enumerate(mv[40:100]):
        if c == me:
            out.add(('rlate', x // 3, y // 3))
    out.add(('rlen', min(len(mv) // 40, 8)))
    return out


def all3_tokens(sgf, color):
    return all2_tokens(sgf, color) | raw3_tokens(sgf, color)


OPP_TYPES = tuple('o' + t for t in ('pre', 'own', 'cor', 'pt', 'rep', 'rown', 'rpre', 'rcor', 'rpt'))


def opp_tokens(sgf, color):
    """The same tokens seen from the opponent's side, types prefixed with 'o' (players meet the same opponents
    again, and opponents answer the player's habits)."""
    other = 'W' if color == 'B' else 'B'
    return {('o' + t[0],) + tuple(t[1:]) for t in all_tokens(sgf, other) if t[0] != 'hd'}


def both_tokens(sgf, color):
    return all_tokens(sgf, color) | opp_tokens(sgf, color)


FINAL_W = {'pre': 0.25, 'own': 0.5, 'cor': 0.6, 'pt': 0.4, 'rep': 0.15, 'rown': 1.0, 'rpre': 0.15, 'rcor': 1.0,
           'rpt': 0.3, 'hd': 1.0}
FINAL_ALPHA = 1 / 12


def tune():
    t0 = time.time()
    d = pd.read_csv('tests/player_identification_candidates_public.csv')
    toks = [all_tokens(s, c) for s, c in zip(d['sgf_content'].values, d['color'].values)]
    log('tokenised %d games (%.0f s); raw tokens per game %.1f' % (
        len(toks), time.time() - t0, np.mean([sum(t[0] in RAW_TYPES for t in ts) for ts in toks])))
    by = collections.defaultdict(list)
    for i, p in enumerate(d['player_id'].values):
        by[p].append(i)
    setups = []
    for n_ref, sizes in ((80, (5, 10, 15, 20)), (10, (1, 2, 3, 5))):
        rng = np.random.default_rng(0)
        ref_t, ref_p, rest = [], [], {}
        for p, idx in by.items():
            idx = list(rng.permutation(idx))
            ref_t += [toks[i] for i in idx[:n_ref]]
            ref_p += [p] * n_ref
            rest[p] = idx[n_ref:]
        index = Index(ref_t, ref_p)
        queries = []
        for q in sizes:
            for p, idx in rest.items():
                queries.append((q, [toks[i] for i in rng.choice(idx, q, replace=False)], index.pidx[p]))
        setups.append((n_ref, index, queries))

    def evaluate(w, alpha):
        out = {}
        for n_ref, index, queries in setups:
            acc = collections.defaultdict(list)
            for q, qt, t in queries:
                qt2 = [{x for x in ts if w.get(x[0], 0) > 0} for ts in qt]
                acc[q].append(comp_rank_score(index.score(qt2, w, alpha), t)[0])
            out['ref%d' % n_ref] = round(float(np.mean([np.mean(v) for v in acc.values()])), 4)
            for q, v in acc.items():
                out['ref%d_q%d' % (n_ref, q)] = round(float(np.mean(v)), 4)
        out['both'] = round((out['ref80'] + out['ref10']) / 2, 4)
        return out

    w = dict(BASE_W, **{k: 0.0 for k in RAW_TYPES})
    alpha = 1 / 3
    best = evaluate(w, alpha)
    log('baseline (no raw tokens): %s' % json.dumps(best))
    for k in RAW_TYPES:                       # each raw type alone on top of the base
        for v in (0.3, 1.0):
            r = evaluate(dict(w, **{k: v}), alpha)
            log('alone %s=%.2f: both %.4f (ref80 %.4f, ref10 %.4f)' % (k, v, r['both'], r['ref80'], r['ref10']))
    grid = {k: (0.3, 1.0) for k in RAW_TYPES}
    grid.update({'pre': (0.25, 1.0), 'own': (0.5, 1.5), 'cor': (0.15, 0.6), 'pt': (0.4, 1.2), 'rep': (0.15, 0.6)})
    for rnd in range(2):
        for k, vals in grid.items():
            for v in vals:
                w2 = dict(w)
                w2[k] = v if rnd == 0 else (w[k] + v) / 2
                r = evaluate(w2, alpha)
                log('try %s=%.3f: both %.4f (ref80 %.4f, ref10 %.4f)' % (k, w2[k], r['both'], r['ref80'], r['ref10']))
                if r['both'] > best['both']:
                    best, w = r, w2
        for a2 in (alpha / 2, alpha * 2):
            r = evaluate(w, a2)
            log('try alpha=%.3f: both %.4f' % (a2, r['both']))
            if r['both'] > best['both']:
                best, alpha = r, a2
        log('round %d best w=%s alpha=%g: %s (%.0f s)' % (rnd, w, alpha, json.dumps(best), time.time() - t0))
    log('FINAL raw w=%s alpha=%g' % (json.dumps(w), alpha))


def tune_opp():
    """Coordinate search over the weights of the opponent-side token types, player-side weights fixed."""
    t0 = time.time()
    d = pd.read_csv('tests/player_identification_candidates_public.csv')
    toks = [both_tokens(s, c) for s, c in zip(d['sgf_content'].values, d['color'].values)]
    log('[opp] tokenised %d games (%.0f s)' % (len(toks), time.time() - t0))
    by = collections.defaultdict(list)
    for i, p in enumerate(d['player_id'].values):
        by[p].append(i)
    setups = []
    for n_ref, sizes in ((80, (5, 10, 15, 20)), (10, (1, 2, 3, 5))):
        rng = np.random.default_rng(0)
        ref_t, ref_p, rest = [], [], {}
        for p, idx in by.items():
            idx = list(rng.permutation(idx))
            ref_t += [toks[i] for i in idx[:n_ref]]
            ref_p += [p] * n_ref
            rest[p] = idx[n_ref:]
        index = Index(ref_t, ref_p)
        queries = []
        for q in sizes:
            for p, idx in rest.items():
                queries.append((q, [toks[i] for i in rng.choice(idx, q, replace=False)], index.pidx[p]))
        setups.append((n_ref, index, queries))

    def evaluate(w, alpha):
        out = {}
        for n_ref, index, queries in setups:
            acc = collections.defaultdict(list)
            for q, qt, t in queries:
                qt2 = [{x for x in ts if w.get(x[0], 0) > 0} for ts in qt]
                acc[q].append(comp_rank_score(index.score(qt2, w, alpha), t)[0])
            out['ref%d' % n_ref] = round(float(np.mean([np.mean(v) for v in acc.values()])), 4)
            for q, v in acc.items():
                out['ref%d_q%d' % (n_ref, q)] = round(float(np.mean(v)), 4)
        out['both'] = round((out['ref80'] + out['ref10']) / 2, 4)
        return out

    w = dict(FINAL_W, **{k: 0.0 for k in OPP_TYPES})
    alpha = FINAL_ALPHA
    best = evaluate(w, alpha)
    log('[opp] baseline (player side only): %s' % json.dumps(best))
    for rnd in range(2):
        for k in OPP_TYPES:
            for v in ((0.15, 0.5) if rnd == 0 else (w[k] * 0.5 + 0.05, w[k] * 1.5 + 0.1)):
                w2 = dict(w)
                w2[k] = v
                r = evaluate(w2, alpha)
                log('[opp] try %s=%.3f: both %.4f (ref80 %.4f, ref10 %.4f)' % (k, v, r['both'], r['ref80'], r['ref10']))
                if r['both'] > best['both']:
                    best, w = r, w2
        for a2 in (alpha / 2, alpha * 2):
            r = evaluate(w, a2)
            log('[opp] try alpha=%.4f: both %.4f' % (a2, r['both']))
            if r['both'] > best['both']:
                best, alpha = r, a2
        log('[opp] round %d best w=%s alpha=%g: %s (%.0f s)' % (rnd, json.dumps(w), alpha, json.dumps(best), time.time() - t0))
    log('[opp] FINAL w=%s alpha=%g' % (json.dumps(w), alpha))


def tune_raw2(target='both', start=None, start_alpha=None, family=2):
    """Coordinate search over the weights of the raw2 token types (others fixed at FINAL_W), then all weights."""
    t0 = time.time()
    d = pd.read_csv('tests/player_identification_candidates_public.csv')
    fn = all3_tokens if family == 3 else all2_tokens
    toks = [fn(s, c) for s, c in zip(d['sgf_content'].values, d['color'].values)]
    log('[raw2] tokenised %d games with family %d (%.0f s)' % (len(toks), family, time.time() - t0))
    by = collections.defaultdict(list)
    for i, p in enumerate(d['player_id'].values):
        by[p].append(i)
    setups = []
    for n_ref, sizes in ((80, (5, 10, 15, 20)), (10, (1, 2, 3, 5))):
        rng = np.random.default_rng(0)
        ref_t, ref_p, rest = [], [], {}
        for p, idx in by.items():
            idx = list(rng.permutation(idx))
            ref_t += [toks[i] for i in idx[:n_ref]]
            ref_p += [p] * n_ref
            rest[p] = idx[n_ref:]
        index = Index(ref_t, ref_p)
        queries = []
        for q in sizes:
            for p, idx in rest.items():
                queries.append((q, [toks[i] for i in rng.choice(idx, q, replace=False)], index.pidx[p]))
        setups.append((n_ref, index, queries))

    def evaluate(w, alpha):
        out = {}
        for n_ref, index, queries in setups:
            acc = collections.defaultdict(list)
            for q, qt, t in queries:
                qt2 = [{x for x in ts if w.get(x[0], 0) > 0} for ts in qt]
                acc[q].append(comp_rank_score(index.score(qt2, w, alpha), t)[0])
            out['ref%d' % n_ref] = round(float(np.mean([np.mean(v) for v in acc.values()])), 4)
            for q, v in acc.items():
                out['ref%d_q%d' % (n_ref, q)] = round(float(np.mean(v)), 4)
        out['both'] = round((out['ref80'] + out['ref10']) / 2, 4)
        out['obj'] = out[target]
        return out

    w = dict(start) if start else dict(FINAL_W, **{k: 0.0 for k in RAW2_TYPES})
    new_types = RAW3_TYPES if family == 3 else RAW2_TYPES
    for k in new_types:
        w.setdefault(k, 0.0)
    alpha = start_alpha or FINAL_ALPHA
    best = evaluate(w, alpha)
    log('[raw2] baseline: %s' % json.dumps(best))
    keys = list(new_types) + [k for k in w if k not in new_types]
    for rnd in range(2):
        for k in keys:
            vals = (0.15, 0.5, 1.0) if (rnd == 0 and k in new_types) else (w[k] * 0.6, w[k] * 1.5 + (0.1 if w[k] == 0 else 0))
            for v in vals:
                w2 = dict(w)
                w2[k] = v
                r = evaluate(w2, alpha)
                log('[raw2] try %s=%.3f: both %.4f (ref80 %.4f, ref10 %.4f)' % (k, v, r['both'], r['ref80'], r['ref10']))
                if r['obj'] > best['obj']:
                    best, w = r, w2
        for a2 in (alpha / 2, alpha * 2):
            r = evaluate(w, a2)
            log('[raw2] try alpha=%.4f: both %.4f (ref10 %.4f)' % (a2, r['both'], r['ref10']))
            if r['obj'] > best['obj']:
                best, alpha = r, a2
        log('[raw2] round %d best w=%s alpha=%g: %s (%.0f s)' % (rnd, json.dumps(w), alpha, json.dumps(best), time.time() - t0))
    log('[raw2] FINAL (target %s) w=%s alpha=%g' % (target, json.dumps(w), alpha))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tune', action='store_true')
    ap.add_argument('--tune-opp', action='store_true')
    ap.add_argument('--tune-raw2', action='store_true')
    ap.add_argument('--target', default='both', choices=['both', 'ref10', 'ref80'])
    ap.add_argument('--family', type=int, default=2, help='2: tune with the raw2 tokens, 3: add the raw3 tokens')
    ap.add_argument('--start', default='', help='json weights to start from (with --start-alpha)')
    ap.add_argument('--start-alpha', type=float, default=0.0)
    a = ap.parse_args()
    if a.tune:
        tune()
    if a.tune_opp:
        tune_opp()
    if a.tune_raw2:
        tune_raw2(a.target, json.loads(a.start) if a.start else None, a.start_alpha or None, a.family)


if __name__ == '__main__':
    main()
