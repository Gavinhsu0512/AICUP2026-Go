"""Train the move-level rank network (SE) on the training games.  GPU; resumable; stops at a set time.

    <env python> tools/se_train.py --run se1 --stop-at 08:30 [--budget-hours 20] [--channels 128 --blocks 10]
The learning rate follows warm-up + cosine decay over --budget-hours of *training* time summed over all sessions of
the run, so the run can be spread over several nights (each session resumes from se_runs/<run>/last.pt).
Validation (every --val-min minutes and at the end) on the calibration players, who are never trained on:
per-move accuracy / NLL, and the competition score of pseudo-questions (5 / 10 / 15 games) decoded from the
summed per-move log-likelihoods.
"""
import argparse
import datetime as dt
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'tools'))
from aicup_common import Logger, keep_awake  # noqa: E402
from se_data import NN, NPLANES, NSCAL, SYM, SYM_INV, apply_sym, game_samples, sample_at  # noqa: E402
from se_model import NLEV, SENet, ordinal_targets  # noqa: E402

DATA = os.path.join(HERE, 'se_data')
E1 = math.exp(-1)
log = None


# ---------------------------------------------------------------- data
class TrainStream(torch.utils.data.IterableDataset):
    """Independent random samples: a move of a labelled player drawn uniformly from all training moves, its game
    replayed up to that move.  (A first version filled a shuffle buffer with whole games; batches then held many
    positions of the same ~200 games and the network memorised the games -- 57 % training move accuracy against
    12 % on held-out players.  Drawing every sample from a different random game removes that.)"""

    def __init__(self, batch, buf, seed, sym=False):
        super().__init__()
        self.batch, self.buf, self.seed, self.sym = batch, buf, seed, sym

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        a = {k: np.load(os.path.join(DATA, 'train', k + '.npy'), mmap_mode='r')
             for k in ('moves', 'colors', 'offsets', 'hd', 'who', 'level')}
        off = np.asarray(a['offsets'])
        moves, colors = a['moves'], a['colors']
        hd, who, level = np.asarray(a['hd']), np.asarray(a['who']), np.asarray(a['level'])
        lens = off[1:] - off[:-1]
        cum = np.cumsum(lens)            # sample games in proportion to their length (~ number of the player's moves)
        rng = np.random.default_rng(self.seed * 7919 + wid)
        B = self.batch
        while True:
            planes = np.zeros((B, NPLANES, NN), np.uint8)
            scal = np.zeros((B, NSCAL), np.float32)
            act = np.zeros(B, np.int64)
            lab = np.zeros(B, np.int64)
            k = 0
            while k < B:
                g = int(np.searchsorted(cum, rng.integers(0, cum[-1]), side='right'))
                s, e = int(off[g]), int(off[g + 1])
                col = np.asarray(colors[s:e])
                side = np.flatnonzero(col == who[g])
                if len(side) == 0:
                    continue
                t = int(side[rng.integers(len(side))])
                act[k] = sample_at(np.asarray(moves[s:e]), col, int(hd[g]), t, planes[k], scal[k])
                lab[k] = level[g]
                k += 1
            if self.sym:                 # random board symmetry per sample (the level does not depend on it)
                apply_sym(planes, act, rng.integers(0, 8, B))
            yield torch.from_numpy(planes), torch.from_numpy(scal), torch.from_numpy(act), torch.from_numpy(lab)


# ---------------------------------------------------------------- validation
def es_decode(p):
    s = p.copy()
    s[:, 1:] += E1 * p[:, :-1]
    s[:, :-1] += E1 * p[:, 1:]
    return s.argmax(1)


def comp_score(pred, true):
    d = np.abs(np.asarray(pred) - np.asarray(true))
    return float(np.mean(np.where(d == 0, 1.0, np.where(d == 1, E1, 0.0))))


def _subset(a, keep):
    """Select games (boolean mask) from a packed game dict."""
    off = a['offsets']
    idx = np.where(keep)[0]
    seg = [np.arange(off[g], off[g + 1]) for g in idx]
    mv_idx = np.concatenate(seg) if seg else np.zeros(0, np.int64)
    lens = np.array([len(s) for s in seg], np.int64)
    out = {k: v[idx] for k, v in a.items() if k not in ('moves', 'colors', 'offsets')}
    out['moves'] = a['moves'][mv_idx]
    out['colors'] = a['colors'][mv_idx]
    out['offsets'] = np.concatenate([[0], np.cumsum(lens)])
    return out


class CalibEval:
    def __init__(self, path=os.path.join(DATA, 'calib.npz'), seed=11, max_players=0):
        with np.load(path) as d:
            self.a = {k: d[k] for k in d.files}
        if max_players and 'player' in self.a:       # quick tests: keep the games of the first players only
            keep = self.a['player'] < max_players
            self.a = _subset(self.a, keep)
        a = self.a
        self.n_games = len(a['who'])
        rng = np.random.default_rng(seed)
        self.questions = []
        for p in (np.unique(a['player']) if 'level' in a else []):
            gs = np.where(a['player'] == p)[0]
            for size in (5, 10, 15):
                if size <= len(gs):
                    for _ in range(2):
                        self.questions.append((rng.choice(gs, size, replace=False), int(a['level'][gs[0]]), size))

    @torch.no_grad()
    def game_sums(self, model, dev, who_mode='player', chunk=128, bs=2048, syms=(0,)):
        """Per game: summed log-softmax over the moves of the labelled player ('player') or the opponent ('opp').
        syms: board symmetries averaged per move (test-time augmentation; (0,) = none)."""
        a = self.a
        sums = np.zeros((self.n_games, NLEV), np.float64)
        cnt = np.zeros(self.n_games, np.int64)
        correct = 0.0
        nll = 0.0
        cap = 40000
        planes = np.zeros((cap, NPLANES, NN), np.uint8)
        scal = np.zeros((cap, NSCAL), np.float32)
        act = np.zeros(cap, np.int64)
        gidx = np.zeros(cap, np.int64)
        model.eval()
        for c0 in range(0, self.n_games, chunk):
            k = 0
            for g in range(c0, min(c0 + chunk, self.n_games)):
                s, e = int(a['offsets'][g]), int(a['offsets'][g + 1])
                side = int(a['who'][g]) if who_mode == 'player' else 1 - int(a['who'][g])
                k1 = game_samples(a['moves'][s:e], a['colors'][s:e], int(a['hd'][g]), side, planes, scal, act, start=k)
                gidx[k:k1] = g
                k = k1
            for b0 in range(0, k, bs):
                b1 = min(k, b0 + bs)
                lp = 0.0
                for sy in syms:
                    pl_s, ac_s = planes[b0:b1], act[b0:b1]
                    if sy:
                        pl_s = pl_s[:, :, SYM[sy]]
                        ac_s = np.where(ac_s < NN, SYM_INV[sy][np.minimum(ac_s, NN - 1)], ac_s)
                    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
                        lg = model(torch.from_numpy(np.ascontiguousarray(pl_s)).to(dev),
                                   torch.from_numpy(scal[b0:b1]).to(dev), torch.from_numpy(ac_s).to(dev))
                    lp = lp + F.log_softmax(lg.float(), -1).cpu().numpy()
                lp = lp / len(syms)
                gi = gidx[b0:b1]
                np.add.at(sums, gi, lp)
                np.add.at(cnt, gi, 1)
                if 'level' in a:
                    y = a['level'][gi]
                    correct += float((lp.argmax(1) == y).sum())
                    nll -= float(lp[np.arange(len(y)), y].sum())
        model.train()
        return sums, cnt, correct, nll

    def evaluate(self, model, dev):
        t0 = time.time()
        sums, cnt, correct, nll = self.game_sums(model, dev)
        a = self.a
        n = cnt.sum()
        res = {'move_acc': correct / n, 'move_nll': nll / n,
               'game_score': comp_score(sums.argmax(1), a['level'])}
        S = np.array([sums[q].sum(0) for q, _, _ in self.questions])
        C = np.array([cnt[q].sum() for q, _, _ in self.questions])
        y = np.array([lv for _, lv, _ in self.questions])
        sz = np.array([s for _, _, s in self.questions])
        res['q_argmax'] = comp_score(S.argmax(1), y)
        best = (0, None)
        for k in (3, 10, 30, 100, 300):
            m = S / C[:, None] * k
            p = np.exp(m - m.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            sc = comp_score(es_decode(p), y)
            if sc > best[0]:
                best = (sc, k)
        res['q_es'], res['q_es_k'] = best
        res['q_argmax_by_size'] = {int(s): round(comp_score(S[sz == s].argmax(1), y[sz == s]), 4) for s in (5, 10, 15)}
        res['eval_s'] = round(time.time() - t0, 1)
        return res


# ---------------------------------------------------------------- main
def main():
    global log
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='se1')
    ap.add_argument('--stop-at', default='', help='HH:MM local time to save and stop')
    ap.add_argument('--max-minutes', type=float, default=0, help='testing: stop after this many minutes')
    ap.add_argument('--budget-hours', type=float, default=20.0, help='training hours of the whole cosine schedule')
    ap.add_argument('--channels', type=int, default=128)
    ap.add_argument('--blocks', type=int, default=10)
    ap.add_argument('--batch', type=int, default=512)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--smooth', type=float, default=0.1)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--buf', type=int, default=24576)
    ap.add_argument('--val-min', type=float, default=45)
    ap.add_argument('--cpu', action='store_true', help='testing without a GPU')
    ap.add_argument('--val-players', type=int, default=0, help='testing: validate on this many calibration players')
    ap.add_argument('--sym', action='store_true', help='random board symmetry per training sample')
    ap.add_argument('--init-from', default='', help='new run: start from the weights of se_runs/<run>/best.pt')
    ap.add_argument('--warmup', type=int, default=2000)
    a = ap.parse_args()
    run_dir = os.path.join(HERE, 'se_runs', a.run)
    os.makedirs(run_dir, exist_ok=True)
    log = Logger(os.path.join(HERE, 'logs', 'se_train_%s.log' % a.run))
    keep_awake()
    stop = None
    if a.stop_at:
        h, m = map(int, a.stop_at.split(':'))
        now = dt.datetime.now()
        stop = now.replace(hour=h, minute=m, second=0, microsecond=0)
        if stop <= now:
            stop += dt.timedelta(days=1)
    if a.max_minutes:
        lim = dt.datetime.now() + dt.timedelta(minutes=a.max_minutes)
        stop = min(stop, lim) if stop else lim
    dev = torch.device('cpu' if a.cpu or not torch.cuda.is_available() else 'cuda')
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    ck_path = os.path.join(run_dir, 'last.pt')
    state = torch.load(ck_path, map_location='cpu', weights_only=False) if os.path.exists(ck_path) else None
    cfg = state['config'] if state else dict(channels=a.channels, blocks=a.blocks)
    model = SENet(**cfg).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    step, train_s, session = 0, 0.0, 0
    best = -1.0
    if state:
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['opt'])
        step, train_s, session, best = state['step'], state['train_s'], state['session'] + 1, state.get('best', -1.0)
    elif a.init_from:
        src = torch.load(os.path.join(HERE, 'se_runs', a.init_from, 'best.pt'), map_location='cpu', weights_only=False)
        assert src['config'] == cfg, (src['config'], cfg)
        model.load_state_dict(src['model'])
        log('weights initialised from %s/best.pt (step %d, val %s)' % (a.init_from, src['step'], src.get('val', {}).get('q_es')))
    budget = a.budget_hours * 3600
    log('===== SE train run %s session %d: %s on %s, step %d, %.2f h trained of %.1f h budget, stop at %s =====' % (
        a.run, session, cfg, dev, step, train_s / 3600, a.budget_hours, stop))
    nparam = sum(p.numel() for p in model.parameters())
    log('parameters: %.2f M; batch %d, lr %g, wd %g, smooth %g, workers %d, sym %s, warmup %d' % (
        nparam / 1e6, a.batch, a.lr, a.wd, a.smooth, a.workers, a.sym, a.warmup))
    cal = CalibEval(max_players=a.val_players)
    log('calibration set: %d games, %d pseudo-questions' % (cal.n_games, len(cal.questions)))
    ds = TrainStream(a.batch, a.buf, seed=1000 + session + (500 if a.init_from else 0), sym=a.sym)
    loader = torch.utils.data.DataLoader(ds, batch_size=None, num_workers=a.workers, pin_memory=dev.type == 'cuda',
                                         persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers > 0 else None)

    def save(tag, extra=None):
        st = dict(model=model.state_dict(), opt=opt.state_dict(), step=step, train_s=train_s, session=session,
                  config=cfg, best=best, args=vars(a), time=time.strftime('%Y-%m-%d %H:%M:%S'))
        if extra:
            st.update(extra)
        tmp = os.path.join(run_dir, tag + '.tmp')
        torch.save(st, tmp)
        os.replace(tmp, os.path.join(run_dir, tag + '.pt'))

    def validate():
        nonlocal best
        r = cal.evaluate(model, dev)
        r.update(step=step, train_h=round(train_s / 3600, 3))
        log('VAL %s' % json.dumps(r, ensure_ascii=False))
        with open(os.path.join(run_dir, 'val_history.jsonl'), 'a', encoding='utf-8') as f:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
        sc = max(r['q_es'], r['q_argmax'])
        if sc > best:
            best = sc
            save('best', dict(val=r))
            log('new best %.4f -> best.pt' % sc)

    model.train()
    t_last = time.time()
    t_val = time.time()
    agg = dict(n=0, loss=0.0, acc=0.0)
    t_rate = time.time()
    n_rate = 0
    done = False
    for planes, scal, act, y in loader:
        planes = planes.to(dev, non_blocking=True)
        scal = scal.to(dev, non_blocking=True)
        act = act.to(dev, non_blocking=True)
        y = y.to(dev, non_blocking=True)
        now = time.time()
        train_s += now - t_last
        t_last = now
        frac = min(1.0, train_s / budget)
        warm = min(1.0, (step + 1) / a.warmup)
        lr = a.lr * warm * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * frac)))
        for gparam in opt.param_groups:
            gparam['lr'] = lr
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
            logits = model(planes, scal, act)
        lp = F.log_softmax(logits.float(), -1)
        loss = -(ordinal_targets(y, a.smooth) * lp).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        step += 1
        n_rate += len(y)
        if step % 50 == 0:
            agg['n'] += 1
            agg['loss'] += float(loss)
            agg['acc'] += float((lp.argmax(1) == y).float().mean())
        if step % 1000 == 0:
            dtr = time.time() - t_rate
            log('step %d | %.0f samples/s | loss %.4f | move acc %.3f | lr %.2e | %.2f h trained' % (
                step, n_rate / dtr, agg['loss'] / max(1, agg['n']), agg['acc'] / max(1, agg['n']), lr, train_s / 3600))
            agg = dict(n=0, loss=0.0, acc=0.0)
            t_rate, n_rate = time.time(), 0
            save('last')
        if frac >= 1.0:
            done = True
        if done or (stop and dt.datetime.now() >= stop):
            break
        if time.time() - t_val > a.val_min * 60:
            validate()
            t_val = time.time()
            t_last = time.time()        # validation time is not training time
    save('last')
    validate()
    save('last')
    log('session end: step %d, %.2f h trained%s' % (step, train_s / 3600, ' (budget finished)' if done else ''))
    os._exit(0)        # do not wait for the persistent data-loader workers


if __name__ == '__main__':
    main()
