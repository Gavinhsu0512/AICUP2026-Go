"""Pack games for the move-level rank network (SE) into compact arrays.

    <env python> tools/se_prep.py
Output (se_data/):
  train/     all training games (one .npy per array) except those of the calibration players -- moves, colours (int8, 0 = black),
             offsets, who (colour of the labelled player), hd, level (0..9), player (index into players.csv)
  players.csv
  calib.npz  the calibration games = the train1/train2 games in kg_feats/games.csv (players held out from
             training, also used by the KataGo model) -- same arrays + gid, pid index
  test.npz   the rank-test games in kg_feats/games.csv -- same arrays + gid, question index; test_qids.csv
The calibration players are excluded from train.npz completely (all of their games).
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

LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
OUT = os.path.join(HERE, 'se_data')
log = Logger(os.path.join(HERE, 'logs', 'se_prep.log'))


def pack(sgfs, who, extra):
    mv, col, off, hds = [], [], [0], []
    for s in sgfs:
        hd, c, m = parse_sgf(s)
        mv.append(m)
        col.append(c)
        off.append(off[-1] + len(m))
        hds.append(hd)
    arr = dict(moves=np.concatenate(mv).astype(np.int16), colors=np.concatenate(col).astype(np.int8),
               offsets=np.array(off, np.int64), hd=np.array(hds, np.int8),
               who=np.array([0 if w == 'B' else 1 for w in who], np.int8))
    arr.update(extra)
    return arr


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    kg = pd.read_csv('kg_feats/games.csv', dtype={'pid': str, 'qid': str})
    sgf = pd.read_pickle('kg_feats/games_sgf.pkl').set_index('gid')['sgf']
    hold = set(kg.loc[kg['part'].str.startswith('train'), 'pid'])
    log('calibration (held-out) players: %d' % len(hold))
    parts = []
    for li, lv in enumerate(LEVELS):
        d = pd.read_csv('training/train_%s.csv' % lv, usecols=['player_id', 'color', 'sgf_content'])
        d['player_id'] = d['player_id'].astype(str)
        n0 = len(d)
        d = d[~d['player_id'].isin(hold)]
        d['level'] = li
        parts.append(d)
        log('train_%s: %d games, %d after removing calibration players (%.0f s)' % (lv, n0, len(d), time.time() - t0))
    d = pd.concat(parts, ignore_index=True)
    players = pd.DataFrame({'player_id': sorted(d['player_id'].unique())})
    players['idx'] = np.arange(len(players))
    pidx = dict(zip(players['player_id'], players['idx']))
    lv_of = d.groupby('player_id')['level'].first()
    players['level'] = players['player_id'].map(lv_of).values
    players['n_games'] = players['player_id'].map(d['player_id'].value_counts()).values
    players.to_csv(os.path.join(OUT, 'players.csv'), index=False)
    arr = pack(d['sgf_content'].values, d['color'].values,
               dict(level=d['level'].values.astype(np.int8),
                    player=d['player_id'].map(pidx).values.astype(np.int32)))
    # one .npy per array so that the data-loader workers can memory-map them (shared page cache, no copies)
    os.makedirs(os.path.join(OUT, 'train'), exist_ok=True)
    for k, v in arr.items():
        np.save(os.path.join(OUT, 'train', k + '.npy'), v)
    log('train/*.npy: %d games, %d moves, %d players (%.0f s)' % (len(d), len(arr['moves']), len(players), time.time() - t0))
    cal = kg[kg['part'].str.startswith('train')].reset_index(drop=True)
    cp = sorted(cal['pid'].unique())
    cidx = {p: i for i, p in enumerate(cp)}
    arr = pack(sgf.loc[cal['gid']].values, cal['color'].values,
               dict(level=cal['rank'].map(LEVELS.index).values.astype(np.int8), gid=cal['gid'].values.astype(np.int64),
                    player=cal['pid'].map(cidx).values.astype(np.int32)))
    np.savez(os.path.join(OUT, 'calib.npz'), **arr)
    pd.DataFrame({'pid': cp}).to_csv(os.path.join(OUT, 'calib_players.csv'), index=False)
    log('calib.npz: %d games of %d players' % (len(cal), len(cp)))
    te = kg[kg['part'] == 'test'].reset_index(drop=True)
    qids = list(dict.fromkeys(te['qid']))
    qidx = {q: i for i, q in enumerate(qids)}
    arr = pack(sgf.loc[te['gid']].values, te['color'].values,
               dict(gid=te['gid'].values.astype(np.int64), question=te['qid'].map(qidx).values.astype(np.int32)))
    np.savez(os.path.join(OUT, 'test.npz'), **arr)
    pd.DataFrame({'qid': qids}).to_csv(os.path.join(OUT, 'test_qids.csv'), index=False)
    log('test.npz: %d games of %d questions; total %.0f s' % (len(te), len(qids), time.time() - t0))


if __name__ == '__main__':
    main()
