"""Quick check of SE test-time augmentation: per-move accuracy / NLL on some calibration players with 1, 2, 4 and 8
board symmetries averaged.     <env python> tools/tta_check.py [--run se1] [--players 60]"""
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
from se_model import SENet  # noqa: E402
from se_train import CalibEval, comp_score  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--run', default='se1')
ap.add_argument('--ckpt', default='best')
ap.add_argument('--players', type=int, default=60)
a = ap.parse_args()
dev = torch.device('cuda')
st = torch.load(os.path.join(HERE, 'se_runs', a.run, a.ckpt + '.pt'), map_location='cpu', weights_only=False)
model = SENet(**st['config']).to(dev).to(memory_format=torch.channels_last)
model.load_state_dict(st['model'])
ev = CalibEval(max_players=a.players)
for syms in ((0,), (0, 1), (0, 1, 2, 3), tuple(range(8))):
    t0 = time.time()
    sums, cnt, correct, nll = ev.game_sums(model, dev, syms=syms)
    n = cnt.sum()
    print('syms %d: move acc %.4f nll %.4f game score %.4f (%.0f s)' % (
        len(syms), correct / n, nll / n, comp_score(sums.argmax(1), ev.a['level']), time.time() - t0), flush=True)
