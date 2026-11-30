"""Do the games of the rank-test questions also appear in the training files?  (statistics only)

    <env python> tools/dup_check.py
A game is identified by its move sequence (the SGF from the first move on).  For every training record we keep
(level, player, colour); a test game whose key is found in the training data is either the same player's record
(same colour) or the opponent's record (other colour).  Writes outputs/kg/dup_check.json and logs/dup_check.log.
"""
import collections
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
sys.path.insert(0, HERE)
from aicup_common import Logger  # noqa: E402

LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
log = Logger(os.path.join(HERE, 'logs', 'dup_check.log'))


def key(sgf):
    s = str(sgf)
    i = [k for k in (s.find(';B['), s.find(';W[')) if k >= 0]
    body = s[min(i):] if i else s
    return hashlib.md5(body.strip().rstrip(')').strip().encode()).hexdigest()[:16]


def hd_of(sgf):
    s = str(sgf)
    k = s.find('HD[')
    return int(s[k + 3:s.find(']', k)]) if k >= 0 else 0


def main():
    t0 = time.time()
    train = collections.defaultdict(list)
    n_rec = 0
    for li, lv in enumerate(LEVELS):
        d = pd.read_csv('training/train_%s.csv' % lv, usecols=['player_id', 'game_id', 'color', 'sgf_content'])
        for pid, gm, col, sgf in zip(d['player_id'].values, d['game_id'].values, d['color'].values, d['sgf_content'].values):
            train[key(sgf)].append((li, str(pid), col, str(gm)))
        n_rec += len(d)
        log('read train_%s: %d records (%.0f s)' % (lv, len(d), time.time() - t0))
    res = {'train_records': n_rec, 'train_distinct_games': len(train)}
    mult = collections.Counter(len(v) for v in train.values())
    res['train_records_per_game'] = dict(sorted((int(k), int(v)) for k, v in mult.items()))
    # games recorded for both players: level of black vs level of white, same game_id?
    both = [v for v in train.values() if len(v) == 2 and v[0][2] != v[1][2]]
    res['train_games_with_both_players'] = len(both)
    res['both_same_game_id'] = float(np.mean([a[3] == b[3] for a, b in both])) if both else None
    diff = collections.Counter()
    for a, b in both:
        diff[abs(a[0] - b[0])] += 1
    res['both_level_absdiff'] = dict(sorted((int(k), int(v)) for k, v in diff.items()))
    # rank test questions
    out_q = []
    for f, tag in (('tests/rank_prediction_test_public.csv', 'pub'), ('tests/rank_prediction_test_private.csv', 'priv')):
        d = pd.read_csv(f)
        for r in d.to_dict('records'):
            n = int(r['num_games'])
            same = opp = 0
            for k in range(1, n + 1):
                hits = train.get(key(r['sgf_%d' % k]), [])
                col = r['color_%d' % k]
                same += any(h[2] == col for h in hits)
                opp += any(h[2] != col for h in hits)
            out_q.append((tag, n, same, opp))
    q = pd.DataFrame(out_q, columns=['set', 'n', 'same', 'opp'])
    res['rank_test'] = {
        'questions': int(len(q)), 'games': int(q['n'].sum()),
        'games_matched_same_colour': int(q['same'].sum()), 'games_matched_other_colour': int(q['opp'].sum()),
        'questions_with_any_match': int(((q['same'] + q['opp']) > 0).sum()),
        'questions_with_same_colour_match': int((q['same'] > 0).sum()),
        'num_games_hist': {int(k): int(v) for k, v in q['n'].value_counts().sort_index().items()},
        'by_set': {s: {'questions': int(len(g)), 'matched_games_mean': float((g['same'] + g['opp']).mean())}
                   for s, g in q.groupby('set')},
    }
    res['seconds'] = round(time.time() - t0, 1)
    log('result: %s' % json.dumps(res, ensure_ascii=False))
    os.makedirs('outputs/kg', exist_ok=True)
    with open('outputs/kg/dup_check.json', 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
