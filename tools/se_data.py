"""Shared data code for the move-level rank network (SE: strength estimator).

A game is stored as an int16 move array (y * 19 + x in SGF coordinates, top row first; 361 = pass).
Board replay is plain Python (no compiled extension needed); only stones, captures and simple ko are tracked --
the network works out liberties itself.

Input planes for the position before move t, from the side to move:
  0 own stones, 1 opponent stones, 2 empty, 3..10 the last 8 moves (most recent first), 11 ko point
Scalars per sample: hd1 (no-komi game), side to move is white, move number / 300.
"""
import re

import numpy as np

N = 19
NN = N * N
PASS = NN
NPLANES = 12
NSCAL = 3
_MOVE_RE = re.compile(r';([BW])\[([a-t]{0,2})\]')
_HD_RE = re.compile(r'HD\[(\d+)\]')


def _neighbours():
    nb = []
    for p in range(NN):
        y, x = divmod(p, N)
        lst = []
        if y > 0:
            lst.append(p - N)
        if y < N - 1:
            lst.append(p + N)
        if x > 0:
            lst.append(p - 1)
        if x < N - 1:
            lst.append(p + 1)
        nb.append(tuple(lst))
    return tuple(nb)


NB = _neighbours()


def parse_sgf(sgf):
    """-> (hd, colours as np.int8 (0 = black, 1 = white), moves as np.int16)."""
    s = str(sgf)
    m = _HD_RE.search(s)
    hd = int(m.group(1)) if m else 0
    cols, mv = [], []
    for c, xy in _MOVE_RE.findall(s):
        cols.append(0 if c == 'B' else 1)
        if len(xy) == 2 and xy != 'tt':
            mv.append((ord(xy[1]) - 97) * N + (ord(xy[0]) - 97))
        else:
            mv.append(PASS)
    return hd, np.array(cols, np.int8), np.array(mv, np.int16)


class Board:
    """Stones only: 0 empty, 1 black, 2 white; captures and simple ko."""
    __slots__ = ('b', 'ko')

    def __init__(self):
        self.b = bytearray(NN)
        self.ko = -1

    def _dead_group(self, start, color):
        """Stones of the group at ``start`` if it has no liberty, else None (stops at the first liberty)."""
        b = self.b
        stack = [start]
        seen = {start}
        while stack:
            s = stack.pop()
            for q in NB[s]:
                v = b[q]
                if v == 0:
                    return None
                if v == color and q not in seen:
                    seen.add(q)
                    stack.append(q)
        return seen

    def play(self, p, color):
        """color 1 = black, 2 = white.  Illegal input is not checked (records are assumed legal)."""
        self.ko = -1
        if p == PASS:
            return
        b = self.b
        b[p] = color
        opp = 3 - color
        captured = 0
        last_cap = -1
        for q in NB[p]:
            if b[q] == opp:
                g = self._dead_group(q, opp)
                if g:
                    for s in g:
                        b[s] = 0
                    captured += len(g)
                    last_cap = q
        if captured == 0:
            g = self._dead_group(p, color)      # suicide (not allowed on most servers; handle anyway)
            if g:
                for s in g:
                    b[s] = 0
        elif captured == 1:
            # simple ko: the new stone is alone and its only liberty is the captured point
            alone = all(b[q] != color for q in NB[p])
            libs = [q for q in NB[p] if b[q] == 0]
            if alone and len(libs) == 1 and libs[0] == last_cap:
                self.ko = last_cap


def game_samples(moves, colors, hd, who, planes, scal, act, start=0):
    """Replay one game and write a sample for every move of side ``who`` (0 black, 1 white, 2 both).

    planes: uint8 array (>= n, NPLANES, NN) to fill from index ``start``; scal: float32 (>= n, NSCAL);
    act: int64 (>= n,) the move played (PASS = 361).  Returns the index after the last written sample.
    Also returns nothing else: the caller knows which colour each sample belongs to via ``side`` below.
    """
    bd = Board()
    b = bd.b
    k = start
    hist = []
    for t in range(len(moves)):
        c = int(colors[t])
        mv = int(moves[t])
        if who == 2 or c == who:
            arr = np.frombuffer(b, np.uint8)
            own, opp = (1, 2) if c == 0 else (2, 1)
            pl = planes[k]
            pl[0] = arr == own
            pl[1] = arr == opp
            pl[2] = arr == 0
            pl[3:12] = 0
            for j, h in enumerate(hist[-1:-9:-1]):
                if h != PASS:
                    pl[3 + j, h] = 1
            if bd.ko >= 0:
                pl[11, bd.ko] = 1
            scal[k, 0] = 1.0 if hd == 1 else 0.0
            scal[k, 1] = float(c)
            scal[k, 2] = t / 300.0
            act[k] = mv
            k += 1
        bd.play(mv, c + 1)
        hist.append(mv)
    return k


def sample_at(moves, colors, hd, t, pl, sc):
    """Replay moves[:t] and write the input of the position before move t into pl (NPLANES, NN) and sc (NSCAL,)."""
    bd = Board()
    for i in range(t):
        bd.play(int(moves[i]), int(colors[i]) + 1)
    c = int(colors[t])
    arr = np.frombuffer(bd.b, np.uint8)
    own, opp = (1, 2) if c == 0 else (2, 1)
    pl[0] = arr == own
    pl[1] = arr == opp
    pl[2] = arr == 0
    pl[3:12] = 0
    for j in range(8):
        i = t - 1 - j
        if i < 0:
            break
        h = int(moves[i])
        if h != PASS:
            pl[3 + j, h] = 1
    if bd.ko >= 0:
        pl[11, bd.ko] = 1
    sc[0] = 1.0 if hd == 1 else 0.0
    sc[1] = float(c)
    sc[2] = t / 300.0
    return int(moves[t])


def samples_at(moves, colors, hd, ts, planes, scal, act, start=0):
    """Replay a game once and write the positions before the moves ``ts`` (sorted, increasing) into planes[start:],
    scal[start:], act[start:].  Returns the index after the last sample."""
    bd = Board()
    k = start
    j = 0
    nt = len(ts)
    for t in range(len(moves)):
        if j >= nt:
            break
        if t == ts[j]:
            c = int(colors[t])
            arr = np.frombuffer(bd.b, np.uint8)
            own, opp = (1, 2) if c == 0 else (2, 1)
            pl = planes[k]
            pl[0] = arr == own
            pl[1] = arr == opp
            pl[2] = arr == 0
            pl[3:12] = 0
            for h_i in range(8):
                i = t - 1 - h_i
                if i < 0:
                    break
                h = int(moves[i])
                if h != PASS:
                    pl[3 + h_i, h] = 1
            if bd.ko >= 0:
                pl[11, bd.ko] = 1
            scal[k, 0] = 1.0 if hd == 1 else 0.0
            scal[k, 1] = float(c)
            scal[k, 2] = t / 300.0
            act[k] = int(moves[t])
            k += 1
            j += 1
        bd.play(int(moves[t]), int(colors[t]) + 1)
    return k


def count_side(colors, who):
    return len(colors) if who == 2 else int((np.asarray(colors) == who).sum())


def _sym_tables():
    """The 8 board symmetries (0 = identity): a plane transforms as plane[..., SYM[s]]; a point p (the played move)
    goes to SYM_INV[s][p]."""
    idx = np.arange(NN).reshape(N, N)
    maps = []
    for k in range(4):
        r = np.rot90(idx, k)
        maps.append(r.ravel())
        maps.append(r.T.ravel())
    sym = np.array(maps, np.int64)
    inv = np.zeros_like(sym)
    for s in range(8):
        inv[s, sym[s]] = np.arange(NN)
    return sym, inv


SYM, SYM_INV = _sym_tables()


def apply_sym(planes, act, syms):
    """In place: apply symmetry syms[i] to sample i (planes (B, NPLANES, NN), act (B,); a pass stays a pass)."""
    syms = np.asarray(syms)
    for s in range(1, 8):
        m = np.flatnonzero(syms == s)
        if len(m) == 0:
            continue
        planes[m] = planes[m][:, :, SYM[s]]
        a = act[m]
        on = a < NN
        a[on] = SYM_INV[s][a[on]]
        act[m] = a
