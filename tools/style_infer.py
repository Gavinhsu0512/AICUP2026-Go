"""Style embeddings of every candidate game and query game (player identification).

    <env python> tools/style_infer.py --run st1 [--ckpt best]
-> se_feats/style_<run>_<ckpt>.npz with, for each group g in pub, priv, pub2, priv2:
   <g>_cand (n_cand_games, dim) normalised game embeddings, <g>_cand_player (index into the sorted ids),
   <g>_query (n_query_games, dim), <g>_query_question
--parts calibB (or pid,calibB) adds the black games of the calibration players (never trained on; calibB.npz from
calib_black_prep.py, calib.npz = their KataGo subset) as calibB, calibB_player, calibB_level -- a large labelled pool for simulating the 600-candidate test2 setting.  New keys are
merged into an existing output file.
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
from se_model import StyleNet  # noqa: E402
from style_train import DATA, game_embeddings  # noqa: E402

log = Logger(os.path.join(HERE, 'logs', 'style_infer.log'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='st1')
    ap.add_argument('--ckpt', default='best')
    ap.add_argument('--max-moves', type=int, default=120)
    ap.add_argument('--parts', default='pid', help='pid, calibB or pid,calibB')
    ap.add_argument('--bs', type=int, default=4096, help='inference batch (smaller when the GPU is shared)')
    a = ap.parse_args()
    parts = set(a.parts.split(','))
    t0 = time.time()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    st = torch.load(os.path.join(HERE, 'se_runs', a.run, a.ckpt + '.pt'), map_location='cpu', weights_only=False)
    model = StyleNet(**st['config']).to(dev).to(memory_format=torch.channels_last)
    model.load_state_dict(st['model'])
    log('===== style inference %s/%s (step %d) on %s =====' % (a.run, a.ckpt, st['step'], dev))
    os.makedirs(os.path.join(HERE, 'se_feats'), exist_ok=True)
    path = os.path.join(HERE, 'se_feats', 'style_%s_%s.npz' % (a.run, a.ckpt))
    out = {}
    if os.path.exists(path):
        with np.load(path, allow_pickle=True) as f:
            out = {k: f[k] for k in f.files}
    for cal in ('calib', 'calibB'):
        if cal not in parts:
            continue
        with np.load(os.path.join(DATA, cal + '.npz')) as d:
            arr = {k: d[k] for k in d.files}
        games = np.flatnonzero(arr['who'] == 0)              # black games only, as in the test files
        emb = game_embeddings(model, dev, arr, games, max_moves=a.max_moves, bs=a.bs)
        out[cal] = emb.astype(np.float16)
        out[cal + '_player'] = arr['player'][games]
        out[cal + '_level'] = arr['level'][games]
        log('%s: %d black games of %d players (%.0f s)' % (cal, len(games), len(np.unique(arr['player'][games])), time.time() - t0))
    for g in (('pub', 'priv', 'pub2', 'priv2') if 'pid' in parts else ()):
        for part, key in (('cand', 'player'), ('query', 'question')):
            with np.load(os.path.join(DATA, 'pid_%s_%s.npz' % (g, part)), allow_pickle=True) as d:
                arr = {k: d[k] for k in d.files}
            emb = game_embeddings(model, dev, arr, np.arange(len(arr['who'])), max_moves=a.max_moves, bs=a.bs)
            out['%s_%s' % (g, part)] = emb.astype(np.float16)
            out['%s_%s_%s' % (g, part, key)] = arr[key]
            log('%s %s: %d games (%.0f s)' % (g, part, len(emb), time.time() - t0))
    np.savez(path, **out)
    log('written %s (%.0f s)' % (path, time.time() - t0))


if __name__ == '__main__':
    main()
