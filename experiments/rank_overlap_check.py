"""Are the rank-test players among the training players?  (GPU, a few minutes.)

    <env python> tools/rank_overlap_check.py [--run st1] [--bs 2048]
The style network's CosFace head is a classifier over the 7,207 training players.  For every rank-test question
(and, as a control, pseudo-questions of the held-out calibration players, who are NOT in the training set) the
games' style embeddings are compared with the head's player vectors; per question: the best training player's mean
cosine, the margin to the second best, and the share of the question's games whose own best player agrees.  If the
test questions match training players much better than the control does, the level of the matched training player
predicts the question's level -> outputs/kg/submission_rank_overlap.csv and outputs/kg/rank_overlap.npz.
Only summary statistics are printed.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'tools'))
from aicup_common import Logger  # noqa: E402
from se_model import StyleNet  # noqa: E402
from style_train import DATA, game_embeddings  # noqa: E402

log = Logger(os.path.join(HERE, 'logs', 'rank_overlap_check.log'))
LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']


def q_stats(C, groups):
    """C: (n_games, n_players) cosines; groups: question index per game -> per question best player, mean cos,
    margin, agreement."""
    out = []
    for g in np.unique(groups):
        rows = C[groups == g]
        m = rows.mean(0)
        o = np.argsort(-m)
        best, second = int(o[0]), int(o[1])
        agree = float((rows.argmax(1) == best).mean())
        out.append((g, best, float(m[best]), float(m[best] - m[second]), agree, len(rows)))
    return pd.DataFrame(out, columns=['q', 'best', 'cos', 'margin', 'agree', 'n'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='st1')
    ap.add_argument('--bs', type=int, default=2048)
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device('cuda')
    st = torch.load(os.path.join(HERE, 'se_runs', a.run, 'best.pt'), map_location='cpu', weights_only=False)
    model = StyleNet(**st['config']).to(dev).to(memory_format=torch.channels_last)
    model.load_state_dict(st['model'])
    W = F.normalize(st['head']['w'].float(), dim=1).numpy()                   # (7207, dim)
    players = pd.read_csv(os.path.join(DATA, 'players.csv'))
    plevel = players.set_index('idx')['level'].reindex(range(len(W))).values
    res = {}
    for name in ('calib', 'test', 'pid_pub2_cand', 'pid_pub_cand'):
        with np.load(os.path.join(DATA, name + '.npz'), allow_pickle=True) as d:
            arr = {k: d[k] for k in d.files if k != 'ids'}
        games = np.arange(len(arr['who']))
        if name == 'pid_pub_cand':                 # 60 candidates x 10 games are enough for the statistics
            games = np.flatnonzero(arr['player'] < 60)
            games = np.concatenate([games[arr['player'][games] == p][:10] for p in range(60)])
        emb = game_embeddings(model, dev, arr, games, bs=a.bs)
        C = emb @ W.T
        if name == 'test':
            groups = arr['question'][games]
        else:                        # pseudo-questions = all (used) games of a player / candidate
            groups = arr['player'][games]
        df = q_stats(C, groups)
        res[name] = (df, C, groups, arr)
        log('%s: %d questions | best cos mean %.3f (q10 %.3f, q50 %.3f, q90 %.3f) | margin mean %.3f (q50 %.3f, q90 %.3f) '
            '| agree mean %.3f (share >= 0.5: %.3f) (%.0f s)' % (
                name, len(df), df['cos'].mean(), df['cos'].quantile(0.1), df['cos'].median(), df['cos'].quantile(0.9),
                df['margin'].mean(), df['margin'].median(), df['margin'].quantile(0.9), df['agree'].mean(),
                (df['agree'] >= 0.5).mean(), time.time() - t0))
    # control: level of the matched training player vs the calibration player's true level
    df, C, groups, arr = res['calib']
    true = np.array([arr['level'][groups == g][0] for g in df['q']])
    pred = plevel[df['best'].values]
    d = np.abs(pred - true)
    log('calib (not in training): matched-player level exact %.3f, within 1 %.3f, competition score %.4f' % (
        (d == 0).mean(), (d <= 1).mean(), np.mean(np.where(d == 0, 1, np.where(d == 1, np.exp(-1), 0)))))
    df, C, groups, arr = res['test']
    pred = plevel[df['best'].values]
    qids = pd.read_csv(os.path.join(DATA, 'test_qids.csv'))['qid'].values
    sub = pd.DataFrame({'question_id': qids[df['q'].values], 'pred_rank': [LEVELS[int(x)] for x in pred]})
    sub['o'] = [(0 if q.startswith('pub') else 1, q) for q in sub['question_id']]
    sub = sub.sort_values('o').drop(columns='o')
    os.makedirs(os.path.join(HERE, 'outputs', 'kg'), exist_ok=True)
    sub.to_csv(os.path.join(HERE, 'outputs', 'kg', 'submission_rank_overlap.csv'), index=False)
    np.savez(os.path.join(HERE, 'outputs', 'kg', 'rank_overlap.npz'), q=df['q'].values, best=df['best'].values,
             cos=df['cos'].values, margin=df['margin'].values, agree=df['agree'].values, level=pred)
    cur = os.path.join(HERE, 'outputs', 'kg', 'submission_rank_kg_se_blend.csv')
    if os.path.exists(cur):
        c = pd.read_csv(cur).set_index('question_id')['pred_rank'].map(LEVELS.index)
        dd = np.abs(c.loc[qids[df['q'].values]].values - pred)        # in df order
        log('test: matched-player level vs current submission: same %.3f, within 1 %.3f' % ((dd == 0).mean(), (dd <= 1).mean()))
        for thr in (0.3, 0.5, 0.7, 0.9):
            m = df['agree'].values >= thr
            log('  questions with agree >= %.1f: %.3f; same level as current there %.3f' % (thr, m.mean(), (dd[m] == 0).mean() if m.any() else float('nan')))
    log('done (%.0f s)' % (time.time() - t0))


if __name__ == '__main__':
    main()
