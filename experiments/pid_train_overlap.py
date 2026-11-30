"""Are some candidates of the player-identification pools training players under a new id?  (CPU, statistics only)

    <env python> tools/pid_train_overlap.py [--run st1]
The style network's CosFace head has one weight vector per training player.  A game of a training player is
classified to that player far more often than chance, so the 10 games of a candidate who is a training player
mostly share one top-1 training player.  The share of the most common top-1 among 10 games is compared with
the calibration players (held out of training, so known not to be training players) and the test-pool candidates.
"""
import argparse
import collections
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'tools'))
from aicup_common import Logger  # noqa: E402

log = Logger(os.path.join(HERE, 'logs', 'pid_train_overlap.log'))


def per_player(E, P, Wn, n_games, rng, s=30.0):
    """For each player with >= n_games games: share of the modal top-1 training player among n_games random games,
    and the best summed log-softmax margin (best minus second best training player)."""
    U = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
    C = U @ Wn.T
    top = C.argmax(1)
    L = s * C
    L = L - L.max(1, keepdims=True)
    L = L - np.log(np.exp(L).sum(1, keepdims=True))
    share, margin, topcos = [], [], []
    for p in np.unique(P):
        idx = np.flatnonzero(P == p)
        if len(idx) < n_games:
            continue
        idx = rng.choice(idx, n_games, replace=False)
        cnt = collections.Counter(top[idx].tolist())
        share.append(cnt.most_common(1)[0][1] / n_games)
        tot = np.sort(L[idx].sum(0))
        margin.append(tot[-1] - tot[-2])
        topcos.append(float(C[idx].max(1).mean()))
    return np.array(share), np.array(margin), np.array(topcos)


def q(x):
    return ' '.join('%s%.2f' % (k, v) for k, v in zip(('q10:', 'q50:', 'q90:', 'q99:'), np.quantile(x, [0.1, 0.5, 0.9, 0.99])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='st1')
    a = ap.parse_args()
    st = torch.load(os.path.join(HERE, 'se_runs', a.run, 'best.pt'), map_location='cpu', weights_only=False)
    W = st['head']['w'].float().numpy()
    Wn = W / np.linalg.norm(W, axis=1, keepdims=True)
    with np.load(os.path.join(HERE, 'se_feats', 'style_%s_best.npz' % a.run)) as f:
        F = {k: f[k] for k in f.files}
    log('===== run %s: head %s; keys %s =====' % (a.run, W.shape, sorted(F)))
    rng = np.random.default_rng(0)
    sets = [('calibB (not training)', 'calibB', 'calibB_player'), ('pub test cand', 'pub_cand', 'pub_cand_player'),
            ('priv test cand', 'priv_cand', 'priv_cand_player'), ('pub2 cand', 'pub2_cand', 'pub2_cand_player'),
            ('priv2 cand', 'priv2_cand', 'priv2_cand_player')]
    for name, ek, pk in sets:
        if ek not in F or pk not in F:
            log('%s: missing' % name)
            continue
        for n in (5, 10):
            sh, mg, tc = per_player(F[ek].astype(np.float32), F[pk], Wn, n, rng)
            log('%-22s n=%2d players %4d | modal share %s | share>=0.6: %.3f | margin %s | top cos %s' % (
                name, n, len(sh), q(sh), float(np.mean(sh >= 0.6)), q(mg), q(tc)))
    # test2 question sets: are their games classified to a training player consistently?
    for g in ('pub2', 'priv2'):
        E, Q = F['%s_query' % g].astype(np.float32), F['%s_query_question' % g]
        U = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
        top = (U @ Wn.T).argmax(1)
        agree = []
        for qi in np.unique(Q):
            idx = np.flatnonzero(Q == qi)
            if len(idx) >= 3:
                agree.append(collections.Counter(top[idx].tolist()).most_common(1)[0][1] / len(idx))
        log('%s questions with >= 3 games: %d, modal share %s' % (g, len(agree), q(np.array(agree))))
    log('done')


if __name__ == '__main__':
    main()
