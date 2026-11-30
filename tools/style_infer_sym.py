"""Style embeddings averaged over board symmetries (test-time augmentation) for a net trained with random symmetries.

    <env python> tools/style_infer_sym.py --run st4 [--syms 8] [--pools pub2,priv2] [--bs 1024]
For every game the positions are embedded under each of the first --syms board symmetries, and the per-move
embeddings are averaged over moves and symmetries.  -> se_feats/style_<run>_<ckpt>_sym<K>.npz with the keys of
style_infer.py for the chosen pools (by default the test2 pools only, where the score can still improve).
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
from se_data import NN, NPLANES, NSCAL, apply_sym, samples_at  # noqa: E402
from se_model import StyleNet  # noqa: E402
from style_train import DATA  # noqa: E402

log = Logger(os.path.join(HERE, 'logs', 'style_infer_sym.log'))


def game_embeddings_sym(model, dev, a, games, syms, max_moves=120, bs=1024):
    model.eval()
    cap = 30000
    planes = np.zeros((cap, NPLANES, NN), np.uint8)
    scal = np.zeros((cap, NSCAL), np.float32)
    act = np.zeros(cap, np.int64)
    owner = np.zeros(cap, np.int64)
    out = np.zeros((len(games), model.config['dim']), np.float32)
    cnt = np.zeros(len(games), np.int64)
    gi = 0
    with torch.no_grad():
        while gi < len(games):
            k = 0
            while gi < len(games) and k < cap - 400:
                g = games[gi]
                s, e = int(a['offsets'][g]), int(a['offsets'][g + 1])
                col = a['colors'][s:e]
                side = np.flatnonzero(col == a['who'][g])[:max_moves]
                k1 = samples_at(a['moves'][s:e], col, int(a['hd'][g]), side, planes, scal, act, start=k)
                owner[k:k1] = gi
                k = k1
                gi += 1
            for sy in syms:
                pl, ac = planes[:k].copy(), act[:k].copy()
                if sy:
                    apply_sym(pl, ac, np.full(k, sy))
                for b0 in range(0, k, bs):
                    b1 = min(k, b0 + bs)
                    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
                        em = model(torch.from_numpy(pl[b0:b1]).to(dev), torch.from_numpy(scal[b0:b1]).to(dev),
                                   torch.from_numpy(ac[b0:b1]).to(dev))
                    em = em.float().cpu().numpy()
                    np.add.at(out, owner[b0:b1], em)
                    np.add.at(cnt, owner[b0:b1], 1)
    out /= np.maximum(cnt, 1)[:, None]
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='st4')
    ap.add_argument('--ckpt', default='best')
    ap.add_argument('--syms', type=int, default=8)
    ap.add_argument('--pools', default='pub2,priv2')
    ap.add_argument('--bs', type=int, default=1024)
    a = ap.parse_args()
    t0 = time.time()
    dev = torch.device('cuda')
    st = torch.load(os.path.join(HERE, 'se_runs', a.run, a.ckpt + '.pt'), map_location='cpu', weights_only=False)
    model = StyleNet(**st['config']).to(dev).to(memory_format=torch.channels_last)
    model.load_state_dict(st['model'])
    syms = list(range(a.syms))
    log('===== symmetric style inference %s/%s (step %d), symmetries %s, pools %s =====' % (
        a.run, a.ckpt, st['step'], syms, a.pools))
    out = {}
    for g in a.pools.split(','):
        for part, key in (('cand', 'player'), ('query', 'question')):
            with np.load(os.path.join(DATA, 'pid_%s_%s.npz' % (g, part)), allow_pickle=True) as d:
                arr = {k: d[k] for k in d.files}
            emb = game_embeddings_sym(model, dev, arr, np.arange(len(arr['who'])), syms, bs=a.bs)
            out['%s_%s' % (g, part)] = emb.astype(np.float16)
            out['%s_%s_%s' % (g, part, key)] = arr[key]
            log('%s %s: %d games (%.0f s)' % (g, part, len(emb), time.time() - t0))
    path = os.path.join(HERE, 'se_feats', 'style_%s_%s_sym%d.npz' % (a.run, a.ckpt, a.syms))
    np.savez(path, **out)
    log('written %s (%.0f s)' % (path, time.time() - t0))


if __name__ == '__main__':
    main()
