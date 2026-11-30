"""Player identification from opening / joseki fingerprints (CPU only).

    <env python> tools/pid_fp.py --eval            # validation on the labelled candidate games
    <env python> tools/pid_fp.py --predict         # outputs/pid/submission_player_fp.csv (+ score matrices)
Online players repeat their openings.  Every game is turned into a set of tokens seen from the player:
  * whole-board opening prefixes of 2..20 moves (canonical over the 8 board symmetries) with the player's colour
  * the player's own first 1..6 moves (canonical)
  * per-corner move sequences of the first 80 moves (corner mapped to the top-left, diagonal-canonical, each move
    marked as the player's or the opponent's) as prefixes of 2..10 moves
  * the player's move points in the first 60 moves (8-fold canonical), and "my reply to the opponent's last move"
    as a relative-offset token
A candidate's profile = in how many of its games each token occurs.  A query scores candidate p by
  sum over query tokens  w_type * log(1 + n_p(token) / (alpha * df(token) / n_games * N_p))
(tokens shared with p count more the rarer they are).  Top-5 by score.
"""
import argparse
import collections
import json
import math
import os
import re
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
sys.path.insert(0, HERE)
from aicup_common import Logger  # noqa: E402

OUT = os.path.join(HERE, 'outputs', 'pid')
RE = re.compile(r';([BW])\[([a-s]{2})\]')
DECAY = [1.0, math.exp(-1), math.exp(-2), math.exp(-3), math.exp(-4)]
log = Logger(os.path.join(HERE, 'logs', 'pid_fp.log'))

SYM = [lambda x, y: (x, y), lambda x, y: (18 - x, y), lambda x, y: (x, 18 - y), lambda x, y: (18 - x, 18 - y),
       lambda x, y: (y, x), lambda x, y: (18 - y, x), lambda x, y: (y, 18 - x), lambda x, y: (18 - y, 18 - x)]
TYPES = ('pre', 'own', 'cor', 'pt', 'rep')


def parse(sgf):
    return [(0 if c == 'B' else 1, ord(a) - 97, ord(b) - 97) for c, (a, b) in RE.findall(str(sgf))]


def canon_point(x, y):
    return min(f(x, y) for f in SYM)


def tokens(sgf, color, max_pre=20, max_own=6, cor_moves=80, cor_len=10, pt_moves=60):
    """Set of (type, key) tokens of one game from the side of the player with ``color`` ('B'/'W')."""
    mv = parse(sgf)
    me = 0 if color == 'B' else 1
    out = set()
    # whole-board prefixes, canonical over the symmetries
    head = [(x, y) for _, x, y in mv[:max_pre]]
    trans = [tuple(f(x, y) for x, y in head) for f in SYM]
    for L in range(2, len(head) + 1):
        out.add(('pre', me, min(t[:L] for t in trans)))
    # the player's own first moves
    own = [(x, y) for c, x, y in mv if c == me][:max_own]
    trans = [tuple(f(x, y) for x, y in own) for f in SYM]
    for L in range(1, len(own) + 1):
        out.add(('own', me, min(t[:L] for t in trans)))
    # corner sequences
    seqs = {0: [], 1: [], 2: [], 3: []}
    for c, x, y in mv[:cor_moves]:
        if x == 9 or y == 9:
            continue
        k = (x > 9) + 2 * (y > 9)
        xx = x if x < 9 else 18 - x
        yy = y if y < 9 else 18 - y
        seqs[k].append((int(c == me), xx, yy))
    for s in seqs.values():
        if len(s) < 2:
            continue
        a = tuple(s[:cor_len])
        b = tuple((w, y, x) for w, x, y in a)
        for L in range(2, len(a) + 1):
            out.add(('cor', min(a[:L], b[:L])))
    # the player's move points early in the game, and replies relative to the opponent's previous move
    prev = None
    for i, (c, x, y) in enumerate(mv[:pt_moves]):
        if c == me:
            out.add(('pt', canon_point(x, y), i // 20))
            if prev is not None:
                dx, dy = x - prev[0], y - prev[1]
                if abs(dx) <= 3 and abs(dy) <= 3:
                    # offset made canonical together with the opponent's point
                    best = min((f(prev[0], prev[1]), f(x, y)) for f in SYM)
                    out.add(('rep', best))
        prev = (x, y)
    return out


class Index:
    def __init__(self, games_tokens, players):
        """games_tokens: list of token sets; players: list of player ids (same length)."""
        self.players = sorted(set(players))
        self.pidx = {p: i for i, p in enumerate(self.players)}
        self.n_games = len(games_tokens)
        self.N = np.zeros(len(self.players))
        cnt = collections.defaultdict(collections.Counter)
        for toks, p in zip(games_tokens, players):
            i = self.pidx[p]
            self.N[i] += 1
            for t in toks:
                cnt[t][i] += 1
        self.df = {t: sum(c.values()) for t, c in cnt.items()}
        self.cnt = {t: (np.fromiter(c.keys(), int), np.fromiter(c.values(), float)) for t, c in cnt.items()}

    def score(self, query_tokens, w, alpha):
        s = np.zeros(len(self.players))
        for toks in query_tokens:
            for t in toks:
                hit = self.cnt.get(t)
                if hit is None:
                    continue
                idx, c = hit
                bg = self.df[t] / self.n_games
                s[idx] += w[t[0]] * np.log1p(c / (alpha * bg * self.N[idx]))
        return s


def comp_rank_score(scores, true_idx):
    r = int((scores > scores[true_idx]).sum())
    return DECAY[r] if r < 5 else 0.0, r == 0


def assign_rank(S, T=1.0):
    """Rank candidates per question under the constraint that different questions belong to different candidates
    (each candidate has at most one query set).  Scores -> per-question log-softmax, linear assignment on the sum,
    the assigned candidate first, the others by score.  Returns an (n_q, n_c) array of ranking scores."""
    from scipy.optimize import linear_sum_assignment
    Z = S / T
    Z = Z - Z.max(1, keepdims=True)
    L = Z - np.log(np.exp(Z).sum(1, keepdims=True))
    r, c = linear_sum_assignment(-L)
    R = L.copy()
    R[r, c] = 1e9
    return R


def evaluate(files, n_ref, sizes, w, alpha, reps=1, seed=0):
    """Split each candidate's games into n_ref reference games and query games (from the rest)."""
    res = {}
    for f in files:
        d = pd.read_csv(f)
        toks = [tokens(s, c) for s, c in zip(d['sgf_content'].values, d['color'].values)]
        by = collections.defaultdict(list)
        for i, p in enumerate(d['player_id'].values):
            by[p].append(i)
        rng = np.random.default_rng(seed)
        ref_t, ref_p, rest = [], [], {}
        for p, idx in by.items():
            idx = list(rng.permutation(idx))
            for i in idx[:n_ref]:
                ref_t.append(toks[i])
                ref_p.append(p)
            rest[p] = idx[n_ref:]
        index = Index(ref_t, ref_p)
        for q in sizes:
            S, truth = [], []
            for p, idx in rest.items():
                if len(idx) < q:
                    continue
                pick = rng.choice(idx, q, replace=False)
                S.append(index.score([toks[i] for i in pick], w, alpha))
                truth.append(index.pidx[p])
            S = np.array(S)
            key = '%s|ref%d|q%d' % (os.path.basename(f)[len('player_identification_'):-4], n_ref, q)
            for name, M in (('', S), ('+assign', assign_rank(S))):
                sc = [comp_rank_score(M[i], t) for i, t in enumerate(truth)]
                res[key + name] = (round(float(np.mean([a for a, _ in sc])), 4), round(float(np.mean([b for _, b in sc])), 4), len(sc))
    return res


def predict(w, alpha, assign='', tag='', scores_tag=''):
    """assign: '' (plain scores), 'test' (one query per candidate in the 400 x 400 pools) or 'all' (also the
    test2 pools: different questions -> different candidates)."""
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for grp, qf, cf in (('pub', 'test_public', 'candidates_public'), ('priv', 'test_private', 'candidates_private'),
                        ('pub2', 'test2_public', 'candidates2_public'), ('priv2', 'test2_private', 'candidates2_private')):
        c = pd.read_csv('tests/player_identification_%s.csv' % cf)
        index = Index([tokens(s, col) for s, col in zip(c['sgf_content'].values, c['color'].values)],
                      list(c['player_id'].values))
        q = pd.read_csv('tests/player_identification_%s.csv' % qf)
        S = np.zeros((len(q), len(index.players)), np.float32)
        recs = q.to_dict('records')
        for i, r in enumerate(recs):
            qt = [tokens(r['sgf_%d' % k], r['color_%d' % k]) for k in range(1, int(r['num_games']) + 1)]
            S[i] = index.score(qt, w, alpha)
        R = assign_rank(S.astype(np.float64)) if (assign == 'all' or (assign == 'test' and '2' not in grp)) else S
        for i, r in enumerate(recs):
            top = np.argsort(-R[i], kind='stable')[:5]
            rows.append([r['question_id']] + [index.players[j] for j in top])
        np.savez_compressed(os.path.join(OUT, 'fp_scores%s_%s.npz' % (scores_tag, grp)), S=S, qids=q['question_id'].values,
                            players=np.array(index.players))
        log('%s: %d questions x %d candidates scored' % (grp, len(q), len(index.players)))
    sub = pd.DataFrame(rows, columns=['question_id', 'top_1', 'top_2', 'top_3', 'top_4', 'top_5'])
    name = 'submission_player_fp%s%s.csv' % ('_assign' + assign if assign else '', tag)
    sub.to_csv(os.path.join(OUT, name), index=False)
    log('written outputs/pid/%s: %d rows' % (name, len(sub)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval', action='store_true')
    ap.add_argument('--predict', action='store_true')
    ap.add_argument('--alpha', type=float, default=1.0)
    ap.add_argument('--w', default='pre=1,own=0.5,cor=0.7,pt=0.3,rep=0.3')
    ap.add_argument('--assign', default='', choices=['', 'test', 'all'])
    ap.add_argument('--tag', default='')
    ap.add_argument('--raw', action='store_true', help='add the orientation-specific tokens of pid_fp_raw.py')
    ap.add_argument('--raw2', action='store_true', help='also the second raw token set (pid_fp_raw.raw2_tokens)')
    a = ap.parse_args()
    w = {k: float(v) for k, v in (kv.split('=') for kv in a.w.split(','))}
    scores_tag = ''
    if a.raw2:
        from pid_fp_raw import all2_tokens
        globals()['tokens'] = all2_tokens
        scores_tag = '_raw2'
    elif a.raw:
        from pid_fp_raw import all_tokens
        globals()['tokens'] = all_tokens          # used by evaluate() and predict()
        scores_tag = '_raw'
    t0 = time.time()
    if a.eval:
        files = ['tests/player_identification_candidates_public.csv']
        res = evaluate(files, 80, (5, 10, 15, 20), w, a.alpha)
        res.update(evaluate(files, 10, (1, 2, 3, 5), w, a.alpha))
        log('EVAL w=%s alpha=%g: %s (%.0f s)' % (a.w, a.alpha, json.dumps(res), time.time() - t0))
    if a.predict:
        predict(w, a.alpha, a.assign, a.tag + scores_tag, scores_tag)
        log('predict done (%.0f s)' % (time.time() - t0))


if __name__ == '__main__':
    main()
