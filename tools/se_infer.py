"""Per-game SE log-likelihood sums for the calibration and the test games (both sides of every game).

    <env python> tools/se_infer.py --run se1 [--ckpt best]
-> se_feats/<run>_<ckpt>.npz with, for the calibration games then the test games (key = gid):
   gid, lp_player (n, 10) summed log-softmax over the labelled player's moves, n_player,
   lp_opp (n, 10) the same over the opponent's moves, n_opp
rank_kg_model.py --se <run>_<ckpt> adds these to its per-game features.
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'tools'))
from aicup_common import Logger  # noqa: E402
from se_model import SENet  # noqa: E402
from se_train import CalibEval, DATA  # noqa: E402

log = Logger(os.path.join(HERE, 'logs', 'se_infer.log'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='se1')
    ap.add_argument('--ckpt', default='best')
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--tta', type=int, default=1, help='average over this many board symmetries')
    a = ap.parse_args()
    syms = tuple(range(a.tta))
    t0 = time.time()
    dev = torch.device('cpu' if a.cpu or not torch.cuda.is_available() else 'cuda')
    st = torch.load(os.path.join(HERE, 'se_runs', a.run, a.ckpt + '.pt'), map_location='cpu', weights_only=False)
    model = SENet(**st['config']).to(dev).to(memory_format=torch.channels_last)
    model.load_state_dict(st['model'])
    model.eval()
    log('===== SE inference: run %s / %s (step %d, %.2f h trained) on %s, tta %d =====' % (
        a.run, a.ckpt, st['step'], st['train_s'] / 3600, dev, a.tta))
    out = {k: [] for k in ('gid', 'lp_player', 'n_player', 'lp_opp', 'n_opp')}
    for name in ('calib', 'test'):
        ev = CalibEval(os.path.join(DATA, name + '.npz'))
        sp, cp, _, _ = ev.game_sums(model, dev, 'player', syms=syms)
        so, co, _, _ = ev.game_sums(model, dev, 'opp', syms=syms)
        out['gid'].append(ev.a['gid'])
        out['lp_player'].append(sp.astype(np.float32))
        out['n_player'].append(cp)
        out['lp_opp'].append(so.astype(np.float32))
        out['n_opp'].append(co)
        log('%s: %d games, %d + %d moves (%.0f s)' % (name, ev.n_games, cp.sum(), co.sum(), time.time() - t0))
    os.makedirs(os.path.join(HERE, 'se_feats'), exist_ok=True)
    path = os.path.join(HERE, 'se_feats', '%s_%s%s.npz' % (a.run, a.ckpt, '_tta%d' % a.tta if a.tta > 1 else ''))
    np.savez(path, **{k: np.concatenate(v) for k, v in out.items()})
    log('written %s (%.0f s)' % (path, time.time() - t0))


if __name__ == '__main__':
    main()
