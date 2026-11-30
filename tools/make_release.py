"""Build the code package that goes with the final reports (CPU).

    <env python> tools/make_release.py [--out final_code]
Copies the scripts of the final pipelines (tools/) and the experiment scripts (experiments/), writes slim network
weights (model weights + config, no optimizer state) to <out>/se_runs/<run>/best.pt for the networks used by the
last submissions (se2, st3, st4b), and writes <out>/MANIFEST.txt with the SHA-256 of every file.
Test data, KataGo files, features and other intermediate outputs are not copied.  Refuses to overwrite <out>.
"""
import argparse
import hashlib
import os
import shutil
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FINAL = [
    'get_data.py', 'kg_setup.py', 'kg_features.py', 'se_prep.py', 'se_data.py', 'se_model.py', 'se_train.py',
    'se_infer.py', 'rank_kg_model.py', 'pid_prep.py', 'pid_fp.py', 'pid_fp_raw.py', 'pid_fp_tune.py', 'style_train.py',
    'style_infer.py', 'style_infer_sym.py', 'merge_style.py', 'pid_combine.py', 'pid_t2eval.py', 'pid_t2tune.py',
    'calib_black_prep.py', 'make_release.py',
]
EXPERIMENTS = [
    'style_tta.py', 'rank_ens.py', 'rank_sink.py', 'rank_style_probe.py', 'rank_opp_ident.py', 'rank_se_model.py',
    'rank_overlap_check.py', 'pid_agree.py', 'pid_t2proj.py', 'pid_t2more.py', 'pid_t2norm.py', 'pid_t2collide.py',
    'pid_t2fp_tune.py', 'pid_train_overlap.py', 'pid_pool_overlap.py', 'pid_sim.py', 'pid_set_eval.py',
    'pid_lda_eval.py', 'pid_fusion.py', 'pid_opp_check.py', 'pid_cross_check.py', 'pid_t2_struct.py', 'dup_check.py',
    'dup_check2.py', 'tta_check.py',
]
RUNS = ['se2', 'st3', 'st4b']
KEEP = ('model', 'config', 'step', 'head', 'n_classes', 'best', 'val', 'train_h')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='final_code')
    a = ap.parse_args()
    import torch
    out = os.path.join(HERE, a.out)
    if os.path.exists(out):
        sys.exit('%s exists; choose another --out' % out)
    os.makedirs(os.path.join(out, 'tools'))
    os.makedirs(os.path.join(out, 'experiments'))
    shutil.copy2(os.path.join(HERE, 'aicup_common.py'), out)
    missing = []
    for names, sub in ((FINAL, 'tools'), (EXPERIMENTS, 'experiments')):
        for n in names:
            src = os.path.join(HERE, 'tools', n)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(out, sub, n))
            else:
                missing.append(n)
    for run in RUNS:
        st = torch.load(os.path.join(HERE, 'se_runs', run, 'best.pt'), map_location='cpu', weights_only=False)
        slim = {k: st[k] for k in KEEP if k in st}
        dropped = sorted(set(st) - set(slim))
        os.makedirs(os.path.join(out, 'se_runs', run))
        torch.save(slim, os.path.join(out, 'se_runs', run, 'best.pt'))
        print('%s: kept %s, dropped %s' % (run, sorted(slim), dropped))
    rows = []
    for root, _, files in os.walk(out):
        for f in sorted(files):
            p = os.path.join(root, f)
            rows.append('%s  %10d  %s' % (sha(p), os.path.getsize(p), os.path.relpath(p, out).replace(os.sep, '/')))
    with open(os.path.join(out, 'MANIFEST.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(sorted(rows, key=lambda r: r.split('  ')[-1])) + '\n')
    print('written %s: %d files; missing %s' % (out, len(rows), missing))


if __name__ == '__main__':
    main()
