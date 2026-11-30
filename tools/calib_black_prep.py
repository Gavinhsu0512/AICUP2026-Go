"""All black games of the 800 calibration (held-out) players, from the training files.

    <env python> tools/calib_black_prep.py
-> se_data/calibB.npz (moves, colors, offsets, hd, who, level, player = index into se_data/calib_players.csv)
   se_data/calibB_sgf.pkl (player_id, level, sgf_content) for the fingerprint model.
The calibration players are never trained on (se_prep.py), so this is a large labelled pool for simulating the
player-identification settings (e.g. 600 candidates x 10 reference games with 1-5 game queries, like test2).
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
from se_prep import LEVELS, pack  # noqa: E402

log = Logger(os.path.join(HERE, 'logs', 'calib_black_prep.log'))


def main():
    t0 = time.time()
    cp = pd.read_csv('se_data/calib_players.csv', dtype={'pid': str})['pid'].tolist()
    cidx = {p: i for i, p in enumerate(cp)}
    parts = []
    for li, lv in enumerate(LEVELS):
        d = pd.read_csv('training/train_%s.csv' % lv, usecols=['player_id', 'color', 'sgf_content'], dtype={'player_id': str})
        d = d[d['player_id'].isin(cidx) & (d['color'] == 'B')].copy()
        d['level'] = li
        parts.append(d)
        log('train_%s: %d black games of %d calibration players (%.0f s)' % (lv, len(d), d['player_id'].nunique(), time.time() - t0))
    d = pd.concat(parts, ignore_index=True)
    arr = pack(d['sgf_content'].values, d['color'].values,
               dict(level=d['level'].values.astype(np.int8), player=d['player_id'].map(cidx).values.astype(np.int32)))
    np.savez(os.path.join('se_data', 'calibB.npz'), **arr)
    d[['player_id', 'level', 'sgf_content']].reset_index(drop=True).to_pickle(os.path.join('se_data', 'calibB_sgf.pkl'))
    n = d['player_id'].value_counts()
    log('calibB.npz: %d games of %d players; games per player min %d, median %d; players with >= 15: %d (%.0f s)' % (
        len(d), len(n), n.min(), n.median(), int((n >= 15).sum()), time.time() - t0))


if __name__ == '__main__':
    main()
