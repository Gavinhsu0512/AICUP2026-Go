"""Pack the player-identification files (candidate pools and query sets) for the style network.

    <env python> tools/pid_prep.py
Output: se_data/pid_<group>_cand.npz and se_data/pid_<group>_query.npz for group in pub, priv, pub2, priv2:
  moves, colors, offsets, hd, who (colour of the player, always black here)
  cand:  player (index into the sorted candidate ids), ids (the sorted ids)
  query: question (index), qids (question ids in file order)
"""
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
from se_data import parse_sgf  # noqa: E402

OUT = os.path.join(HERE, 'se_data')
GROUPS = (('pub', 'test_public', 'candidates_public'), ('priv', 'test_private', 'candidates_private'),
          ('pub2', 'test2_public', 'candidates2_public'), ('priv2', 'test2_private', 'candidates2_private'))
log = Logger(os.path.join(HERE, 'logs', 'pid_prep.log'))


def pack(sgfs, colors, extra):
    mv, col, off, hds = [], [], [0], []
    for s in sgfs:
        hd, c, m = parse_sgf(s)
        mv.append(m)
        col.append(c)
        off.append(off[-1] + len(m))
        hds.append(hd)
    out = dict(moves=np.concatenate(mv).astype(np.int16), colors=np.concatenate(col).astype(np.int8),
               offsets=np.array(off, np.int64), hd=np.array(hds, np.int8),
               who=np.array([0 if c == 'B' else 1 for c in colors], np.int8))
    out.update(extra)
    return out


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    for g, qf, cf in GROUPS:
        c = pd.read_csv('tests/player_identification_%s.csv' % cf)
        ids = np.array(sorted(c['player_id'].astype(str).unique()))
        pos = {p: i for i, p in enumerate(ids)}
        arr = pack(c['sgf_content'].values, c['color'].values,
                   dict(player=c['player_id'].astype(str).map(pos).values.astype(np.int32), ids=ids))
        np.savez(os.path.join(OUT, 'pid_%s_cand.npz' % g), **arr)
        q = pd.read_csv('tests/player_identification_%s.csv' % qf)
        sg, cl, qi = [], [], []
        for i, r in enumerate(q.to_dict('records')):
            for k in range(1, int(r['num_games']) + 1):
                sg.append(r['sgf_%d' % k])
                cl.append(r['color_%d' % k])
                qi.append(i)
        arr = pack(sg, cl, dict(question=np.array(qi, np.int32), qids=q['question_id'].astype(str).values))
        np.savez(os.path.join(OUT, 'pid_%s_query.npz' % g), **arr)
        log('%s: %d candidate games of %d players, %d query games in %d questions (%.0f s)' % (
            g, len(c), len(ids), len(sg), len(q), time.time() - t0))


if __name__ == '__main__':
    main()
