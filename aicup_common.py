"""Torch-free helpers shared by both AI CUP 2026 notebooks.

Logging, Windows sleep prevention, the competition scores, the two aggregation
rules compared in the small-change experiment (homework step 7), submission checks
and the train/val curve plots.  Kept free of torch so it can be imported (and
tested) anywhere.
"""
import ctypes
import math
import os
import sys
import time

import numpy as np
import pandas as pd

LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
RANK_TO_ID = {lv: i for i, lv in enumerate(LEVELS)}
E_INV = math.exp(-1)  # score for a +-1 level miss (Rank), and for a Top-2 hit (Player)
POOLS = (('', 'public'), ('', 'private'), ('2', 'public'), ('2', 'private'))


# ---------------------------------------------------------------------------
# Logging / environment
# ---------------------------------------------------------------------------
class Logger:
    """Print to the notebook and append the same timestamped line to a log file.

    tools/run_pipeline.py tails this file, so the progress also shows up in the
    console window while the notebook runs headless.
    """

    def __init__(self, path):
        self.path = path
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)

    def __call__(self, msg=''):
        line = '[%s] %s' % (time.strftime('%Y-%m-%d %H:%M:%S'), msg)
        print(line, flush=True)
        with open(self.path, 'a', encoding='utf-8') as f:
            f.write(line + '\n')


def keep_awake():
    """Ask Windows not to go to sleep while this process runs (undone when it exits)."""
    if os.name != 'nt':
        return False
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
        return True
    except Exception:
        return False


def ram_gb():
    try:
        import psutil
        return psutil.virtual_memory().total / 2 ** 30
    except Exception:
        pass
    if os.name == 'nt':
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong),
                        ('ullTotalPhys', ctypes.c_ulonglong), ('ullAvailPhys', ctypes.c_ulonglong),
                        ('ullTotalPageFile', ctypes.c_ulonglong), ('ullAvailPageFile', ctypes.c_ulonglong),
                        ('ullTotalVirtual', ctypes.c_ulonglong), ('ullAvailVirtual', ctypes.c_ulonglong),
                        ('sullAvailExtendedVirtual', ctypes.c_ulonglong)]
        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return st.ullTotalPhys / 2 ** 30
    try:
        return os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2 ** 30
    except Exception:
        return None


def cpu_name():
    import platform
    if os.name == 'nt':
        try:
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                               r'HARDWARE\DESCRIPTION\System\CentralProcessor\0')
            return winreg.QueryValueEx(k, 'ProcessorNameString')[0].strip()
        except Exception:
            pass
    return platform.processor() or platform.machine()


def env_int(name, default):
    v = os.environ.get(name, '').strip()
    return int(v) if v else default


def fmt_hms(seconds):
    seconds = int(round(seconds))
    return '%d:%02d:%02d' % (seconds // 3600, seconds % 3600 // 60, seconds % 60)


# ---------------------------------------------------------------------------
# Rank prediction: score, aggregation, submission
# ---------------------------------------------------------------------------
def rank_scores(pred_idx, true_idx):
    """Competition score per question: 1 exact, e^-1 for +-1 level, else 0."""
    diff = np.abs(np.asarray(pred_idx) - np.asarray(true_idx))
    return np.where(diff == 0, 1.0, np.where(diff == 1, E_INV, 0.0))


def _log_softmax(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def aggregate_rank(game_logits, method):
    """Combine the per-game model outputs of one question into one level index.

    prob_mean   : average the softmax probabilities, then argmax  (official baseline)
    logprob_sum : add up the log-probabilities, then argmax       (small change, step 7)
    """
    lp = _log_softmax(game_logits)
    if method == 'prob_mean':
        return int(np.exp(lp).mean(0).argmax())
    if method == 'logprob_sum':
        return int(lp.sum(0).argmax())
    raise ValueError(method)


def rank_submission(cached, method):
    """cached: [(question_id, per-game logits or None), ...] -> submission DataFrame."""
    rows = []
    for qid, z in cached:
        if z is None or len(z) == 0:
            rows.append([qid, LEVELS[0]])  # official fallback when no game could be parsed
        else:
            rows.append([qid, LEVELS[aggregate_rank(z, method)]])
    return pd.DataFrame(rows, columns=['question_id', 'pred_rank'])


def check_rank_submission(sub, test_csvs, expect_rows=None):
    """Raise AssertionError if the platform would reject the file."""
    ids = [q for p in test_csvs for q in pd.read_csv(p, usecols=['question_id'])['question_id']]
    assert list(sub.columns) == ['question_id', 'pred_rank'], list(sub.columns)
    if expect_rows is not None:
        assert len(sub) == expect_rows, ('rows', len(sub), 'expected', expect_rows)
        assert len(ids) == expect_rows, ('test files have', len(ids), 'questions')
    assert sub['question_id'].tolist() == ids[:len(sub)], 'question_id order differs from the test files'
    assert sub['question_id'].is_unique, 'duplicate question_id'
    assert sub['pred_rank'].notna().all() and sub['pred_rank'].isin(LEVELS).all(), 'bad labels'
    return True


def rank_pseudo_questions(players, labels, seed=42, min_games=5, max_games=20):
    """Group validation games of one player into 5-20-game pseudo-questions.

    The validation games have known levels, so both aggregation rules can be scored
    offline exactly like the leaderboard does.  Returns [(game indices, level), ...].
    """
    rng = np.random.default_rng(seed)
    by_player = {}
    for i, (pid, lab) in enumerate(zip(players, labels)):
        by_player.setdefault((pid, int(lab)), []).append(i)
    qs = []
    for key in sorted(by_player):
        idx = np.array(by_player[key])
        rng.shuffle(idx)
        pos = 0
        while len(idx) - pos >= min_games:
            k = min(int(rng.integers(min_games, max_games + 1)), len(idx) - pos)
            qs.append((idx[pos:pos + k], key[1]))
            pos += k
    return qs


def compare_rank_aggregations(logits, players, labels, seed=42):
    """Offline comparison of the two aggregation rules on pseudo-questions."""
    qs = rank_pseudo_questions(players, labels, seed=seed)
    res = {}
    for method in ('prob_mean', 'logprob_sum'):
        pred = [aggregate_rank(logits[idx], method) for idx, _ in qs]
        true = [lab for _, lab in qs]
        s = rank_scores(pred, true)
        res[method] = {'score': float(s.mean()),
                       'exact': float(np.mean(np.array(pred) == np.array(true))),
                       'pred': pred}
    a, b = np.array(res['prob_mean']['pred']), np.array(res['logprob_sum']['pred'])
    out = {'questions': len(qs),
           'games_per_question_mean': float(np.mean([len(i) for i, _ in qs])) if qs else 0.0,
           'prob_mean_score': res['prob_mean']['score'],
           'logprob_sum_score': res['logprob_sum']['score'],
           'prob_mean_exact': res['prob_mean']['exact'],
           'logprob_sum_exact': res['logprob_sum']['exact'],
           'changed_predictions': int((a != b).sum())}
    return out


# ---------------------------------------------------------------------------
# Player identification: score, submission check
# ---------------------------------------------------------------------------
def top5_score(dist, true_col):
    """dist: (Q, P) distances; true_col: (Q,) column of the right player -> mean score."""
    dist = np.asarray(dist)
    order = np.argsort(dist, axis=1)[:, :5]
    s = np.zeros(len(true_col))
    for r in range(min(5, dist.shape[1])):
        s += (order[:, r] == np.asarray(true_col)) * math.exp(-r)
    return float(s.mean())


def check_player_submission(sub, test_dir, expect_rows=None, limit_q=None):
    """Raise AssertionError if the platform would reject the file.

    1,600 rows (pub_, priv_, pub2_, priv2_), same order as the test files, 5 distinct
    ids per row, every id from the same pool as the question (pub2_ -> pub2_p_ ...).
    """
    cols = ['question_id'] + ['top_%d' % i for i in range(1, 6)]
    assert list(sub.columns) == cols, list(sub.columns)
    ids, pool_players = [], {}
    for suffix, split in POOLS:
        t = pd.read_csv(os.path.join(test_dir, 'player_identification_test%s_%s.csv' % (suffix, split)),
                        usecols=['question_id'])['question_id'].tolist()
        ids.extend(t[:limit_q] if limit_q else t)
        c = pd.read_csv(os.path.join(test_dir, 'player_identification_candidates%s_%s.csv' % (suffix, split)),
                        usecols=['player_id'])
        prefix = ('pub' if split == 'public' else 'priv') + suffix + '_'   # pub_, priv_, pub2_, priv2_
        pool_players[prefix] = set(c['player_id'])
    if expect_rows is not None:
        assert len(sub) == expect_rows, ('rows', len(sub), 'expected', expect_rows)
    assert sub['question_id'].tolist() == ids, 'question_id order differs from the test files'
    assert sub['question_id'].is_unique, 'duplicate question_id'
    vals = sub[cols[1:]]
    assert vals.notna().all().all(), 'empty cells'
    for qid, row in zip(sub['question_id'], vals.values.tolist()):
        assert len(set(row)) == 5, ('duplicate players in a row', qid)
        prefix = str(qid).split('_')[0] + '_'  # pub_q_0001 -> pub_, pub2_q_0001 -> pub2_
        assert all(str(p).startswith(prefix + 'p_') for p in row), ('player from another pool', qid, row)
        assert all(p in pool_players[prefix] for p in row), ('player not in this question\'s pool', qid)
    return True


def player_submission_agreement(a, b):
    """How often two Player submissions agree (same Top-1, overlap of the Top-5 sets)."""
    cols = ['top_%d' % i for i in range(1, 6)]
    same_top1 = (a['top_1'].values == b['top_1'].values)
    overlap = [len(set(x) & set(y)) for x, y in zip(a[cols].values.tolist(), b[cols].values.tolist())]
    prefix = a['question_id'].str.split('_').str[0]
    out = {'same_top1': float(same_top1.mean()), 'mean_top5_overlap': float(np.mean(overlap)), 'by_pool': {}}
    for p in prefix.unique():
        m = (prefix == p).values
        out['by_pool'][p] = {'same_top1': float(same_top1[m].mean()),
                             'mean_top5_overlap': float(np.mean(np.array(overlap)[m]))}
    return out


# ---------------------------------------------------------------------------
# Plots (train/val curves for the report)
# ---------------------------------------------------------------------------
def plot_rank_curves(hist, best_epoch, out_png, title=''):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist['epoch'], hist['train_loss'], 'o-', ms=4, label='train loss')
    ax[0].plot(hist['epoch'], hist['val_loss'], 'o-', ms=4, label='val loss')
    ax[0].set_xlabel('epoch'); ax[0].set_ylabel('cross-entropy'); ax[0].set_title('Loss')
    ax[1].plot(hist['epoch'], hist['train_acc'], 'o-', ms=4, label='train acc (%)')
    ax[1].plot(hist['epoch'], hist['val_acc'], 'o-', ms=4, label='val acc (%)')
    ax[1].plot(hist['epoch'], 100 * hist['val_score'], 's--', ms=4, label='val competition score x100')
    ax[1].set_xlabel('epoch'); ax[1].set_title('Accuracy / score')
    for a in ax:
        a.axvline(best_epoch, ls=':', c='gray', lw=1)
        a.set_xticks(list(hist['epoch'])); a.grid(alpha=.3); a.legend()
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    return fig


def plot_player_curves(hist, best_epoch, margin, out_png, title=''):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist['epoch'], hist['loss'], 'o-', ms=4, label='train triplet loss')
    ax[0].plot(hist['epoch'], hist['val_loss'], 'o-', ms=4, label='val triplet loss')
    ax[0].axhline(margin, ls='--', c='gray', lw=1, label='margin = untrained level')
    ax[0].set_xlabel('epoch'); ax[0].set_ylabel('triplet loss'); ax[0].set_title('Loss')
    ax[1].plot(hist['epoch'], hist['val_top5_l2'], 'o-', ms=4, label='val Top-5 score (L2, baseline)')
    ax[1].plot(hist['epoch'], hist['val_top5_cos'], 's--', ms=4, label='val Top-5 score (re-normalised)')
    ax[1].set_xlabel('epoch'); ax[1].set_title('Validation identification score')
    for a in ax:
        a.axvline(best_epoch, ls=':', c='gray', lw=1)
        a.set_xticks(list(hist['epoch'])); a.grid(alpha=.3); a.legend()
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    return fig
