"""Identify the OPPONENT of every rank game among the training players (GPU, a few minutes).

    <env python> tools/rank_opp_ident.py [--run st1] [--bs 1024]
Online opponents are paired by rank, so if the opponent of a game is a training player, that player's known level
is a strong hint for the questioned player's level.  The style network embeds the opponent's moves; its CosFace head
holds one vector per training player.  Per game we keep the 5 best training players and their cosines
(outputs/kg/opp_ident_<calib|test>.npz).  On the calibration players (true level known) the script reports how well
the matched opponents' levels predict the player's level, by match confidence.  Only summary statistics are printed.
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

log = Logger(os.path.join(HERE, 'logs', 'rank_opp_ident.log'))
E1 = np.exp(-1)


def comp(pred, true):
    d = np.abs(np.asarray(pred) - np.asarray(true))
    return float(np.mean(np.where(d == 0, 1.0, np.where(d == 1, E1, 0.0))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='st1')
    ap.add_argument('--bs', type=int, default=1024)
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device('cuda')
    st = torch.load(os.path.join(HERE, 'se_runs', a.run, 'best.pt'), map_location='cpu', weights_only=False)
    model = StyleNet(**st['config']).to(dev).to(memory_format=torch.channels_last)
    model.load_state_dict(st['model'])
    W = F.normalize(st['head']['w'].float(), dim=1).numpy()
    plevel = pd.read_csv(os.path.join(DATA, 'players.csv')).set_index('idx')['level'].reindex(range(len(W))).values
    out = {}
    for name in ('calib', 'test'):
        with np.load(os.path.join(DATA, name + '.npz')) as d:
            arr = {k: d[k] for k in d.files}
        res = {}
        for side, who in (('opp', 1 - arr['who']), ('player', arr['who'])):
            emb = game_embeddings(model, dev, dict(arr, who=who), np.arange(len(who)), bs=a.bs)
            C = emb @ W.T
            top = np.argsort(-C, 1)[:, :5]
            res[side] = (top, np.take_along_axis(C, top, 1))
            log('%s %s side: %d games, best cos mean %.3f, q90 %.3f, q99 %.3f, share > 0.5: %.3f (%.0f s)' % (
                name, side, len(who), res[side][1][:, 0].mean(), np.quantile(res[side][1][:, 0], 0.9),
                np.quantile(res[side][1][:, 0], 0.99), (res[side][1][:, 0] > 0.5).mean(), time.time() - t0))
        np.savez(os.path.join(HERE, 'outputs', 'kg', 'opp_ident_%s.npz' % name), gid=arr['gid'],
                 opp_top=res['opp'][0], opp_cos=res['opp'][1].astype(np.float32),
                 player_top=res['player'][0], player_cos=res['player'][1].astype(np.float32))
        out[name] = (arr, res)
    arr, res = out['calib']
    top, cos = res['opp']
    lv_opp = plevel[top[:, 0]]
    true = arr['level']
    margin = cos[:, 0] - cos[:, 1]
    for thr in (0.0, 0.3, 0.4, 0.5, 0.6, 0.7):
        m = cos[:, 0] > thr
        if m.sum() < 20:
            continue
        log('calib games with opponent match cos > %.1f: %.3f of games; matched level exact %.3f, within 1 %.3f, '
            'score %.4f' % (thr, m.mean(), (lv_opp[m] == true[m]).mean(), (np.abs(lv_opp[m] - true[m]) <= 1).mean(),
                           comp(lv_opp[m], true[m])))
    for thr in (0.02, 0.05, 0.1):
        m = margin > thr
        if m.sum() < 20:
            continue
        log('calib games with opponent margin > %.2f: %.3f of games; matched level exact %.3f, score %.4f' % (
            thr, m.mean(), (lv_opp[m] == true[m]).mean(), comp(lv_opp[m], true[m])))
    # per calibration player: cos-weighted vote of the matched opponents' levels
    for thr in (0.3, 0.4, 0.5):
        pred, tru = [], []
        for p in np.unique(arr['player']):
            g = np.flatnonzero((arr['player'] == p) & (cos[:, 0] > thr))
            if len(g) == 0:
                continue
            votes = np.bincount(lv_opp[g], weights=cos[g, 0], minlength=10)
            pred.append(int(votes.argmax()))
            tru.append(int(true[np.flatnonzero(arr['player'] == p)[0]]))
        log('calib players with >= 1 matched opponent (cos > %.1f): %d of %d; vote level score %.4f (exact %.3f)' % (
            thr, len(pred), len(np.unique(arr['player'])), comp(pred, tru), float(np.mean(np.array(pred) == np.array(tru)))))
    log('done (%.0f s)' % (time.time() - t0))


if __name__ == '__main__':
    main()
