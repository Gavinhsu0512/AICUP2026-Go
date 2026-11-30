"""Cross-task overlap check between the rank-test games, the player-identification files and training (statistics only).

    <env python> tools/dup_check2.py   -> logs/dup_check2.log, outputs/kg/dup_check2.json
"""
import collections
import glob
import json
import os
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'tools'))
from aicup_common import Logger  # noqa: E402
from dup_check import key, LEVELS  # noqa: E402

log = Logger(os.path.join(HERE, 'logs', 'dup_check2.log'))


def question_games(f):
    d = pd.read_csv(f)
    out = []
    for r in d.to_dict('records'):
        for k in range(1, int(r['num_games']) + 1):
            out.append((r['question_id'], key(r['sgf_%d' % k]), r['color_%d' % k]))
    return out


def main():
    t0 = time.time()
    res = {}
    train_players = {}
    train_keys = set()
    for lv in LEVELS:
        d = pd.read_csv('training/train_%s.csv' % lv, usecols=['player_id', 'sgf_content'])
        for p in d['player_id'].unique():
            train_players[str(p)] = lv
        train_keys.update(key(s) for s in d['sgf_content'].values)
    log('training read (%.0f s)' % (time.time() - t0))
    cand = {}
    cand_players = collections.defaultdict(set)
    for f in sorted(glob.glob('tests/player_identification_candidates*.csv')):
        d = pd.read_csv(f)
        tag = os.path.basename(f)[len('player_identification_'):-4]
        for p, s, c in zip(d['player_id'].values, d['sgf_content'].values, d['color'].values):
            cand.setdefault(key(s), []).append((tag, str(p), c))
            cand_players[tag].add(str(p))
        res['cand_' + tag] = {'games': int(len(d)), 'players': len(cand_players[tag]),
                              'players_in_training': sum(p in train_players for p in cand_players[tag]),
                              'games_in_training': int(sum(key(s) in train_keys for s in d['sgf_content'].values))}
    log('candidates read (%.0f s): %s' % (time.time() - t0, res))
    # player-identification test games vs training / candidates
    for f in sorted(glob.glob('tests/player_identification_test*.csv')):
        tag = os.path.basename(f)[len('player_identification_'):-4]
        g = question_games(f)
        res['ptest_' + tag] = {'questions': len({q for q, _, _ in g}), 'games': len(g),
                               'games_in_training': sum(k in train_keys for _, k, _ in g),
                               'games_in_candidates': sum(k in cand for _, k, _ in g)}
    # rank test games vs candidates / player-identification tests / training
    ptest_keys = set()
    for f in sorted(glob.glob('tests/player_identification_test*.csv')):
        ptest_keys.update(k for _, k, _ in question_games(f))
    for f in ('tests/rank_prediction_test_public.csv', 'tests/rank_prediction_test_private.csv'):
        tag = os.path.basename(f)[:-4]
        g = question_games(f)
        in_c = [cand.get(k, []) for _, k, _ in g]
        same_col = sum(any(h[2] == c for h in hs) for (_, _, c), hs in zip(g, in_c))
        res[tag] = {'games': len(g), 'games_in_training': sum(k in train_keys for _, k, _ in g),
                    'games_in_candidates': sum(bool(h) for h in in_c), 'games_in_candidates_same_colour': same_col,
                    'games_in_player_tests': sum(k in ptest_keys for _, k, _ in g)}
    res['seconds'] = round(time.time() - t0, 1)
    log('result: %s' % json.dumps(res, ensure_ascii=False))
    with open('outputs/kg/dup_check2.json', 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
