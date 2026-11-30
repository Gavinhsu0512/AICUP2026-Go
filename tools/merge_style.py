"""Merge style embedding files: the test pools from one file, the test2 pools from another (CPU).

    <env python> tools/merge_style.py --base style_st4_best --test2 style_st4_best_sym8 --out style_st4_symm
-> se_feats/<out>.npz with pub_* / priv_* keys of --base and pub2_* / priv2_* keys of --test2 (e.g. the
symmetry-averaged embeddings that style_infer_sym.py makes for the test2 pools only), usable by pid_combine.py.
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', required=True)
    ap.add_argument('--test2', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    feats = os.path.join(HERE, 'se_feats')
    with np.load(os.path.join(feats, a.base + '.npz'), allow_pickle=True) as f:
        out = {k: f[k] for k in f.files if k.startswith(('pub_', 'priv_'))}
    with np.load(os.path.join(feats, a.test2 + '.npz'), allow_pickle=True) as f:
        t2 = {k: f[k] for k in f.files if k.startswith(('pub2_', 'priv2_'))}
    assert {'pub2_cand', 'priv2_cand', 'pub2_query', 'priv2_query'} <= set(t2), sorted(t2)
    out.update(t2)
    np.savez(os.path.join(feats, a.out + '.npz'), **out)
    print('written se_feats/%s.npz: %s' % (a.out, sorted(out)))


if __name__ == '__main__':
    sys.exit(main())
