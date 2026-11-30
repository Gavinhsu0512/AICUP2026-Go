"""KataGo features for rank prediction (after Kuboki, Ogawa, Hsueh, Yen, Ikeda, AIIDE 2025).

For every game we analyse the labelled player's moves with
  * the KataGo Human SL network under several rank profiles -> log p(actual move | profile)
  * the KataGo main network on every position -> scoreLead / winrate (Black's view) and
    log p(actual move) under the main policy (for score-loss and "AI-likeness" features).

    <env python> tools/kg_features.py [--stop-at HH:MM] [--chunk 400]
Work order: train round 1 -> all rank test games -> train round 2 (resumable, chunked).
Outputs: kg_feats/games.csv, kg_feats/<part>/chunk_XXXX.npz     Log: logs/kg_features.log
"""
import argparse
import datetime as dt
import glob
import json
import math
import os
import re
import subprocess
import sys
import threading
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
sys.path.insert(0, HERE)
from aicup_common import Logger, keep_awake  # noqa: E402

KG = os.path.join(HERE, 'katago')
OUT = os.path.join(HERE, 'kg_feats')
TORCH_LIB = os.path.join(sys.prefix, 'Lib', 'site-packages', 'torch', 'lib')
HUMAN = os.path.join(KG, 'models', 'b18c384nbt-humanv0.bin.gz')
MAIN = os.path.join(KG, 'models', 'kata1-b18c384nbt-s9996604416-d4316597426.bin.gz')
PROFILES = ['rank_15k', 'rank_9k', 'rank_5k', 'rank_2k', 'rank_1d', 'rank_2d', 'rank_3d', 'rank_4d',
            'rank_5d', 'rank_6d', 'rank_8d']
LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
STATUS = os.path.join(HERE, 'logs', 'kg_features.status.json')
log = Logger(os.path.join(HERE, 'logs', 'kg_features.log'))


def set_status(state, **kw):
    with open(STATUS, 'w', encoding='utf-8') as f:
        json.dump(dict(state=state, time=time.strftime('%Y-%m-%d %H:%M:%S'), **kw), f, ensure_ascii=False)


def parse_sgf(sgf):
    hd = re.search(r'HD\[(\d+)\]', sgf)
    hd = int(hd.group(1)) if hd else 0
    mv = re.findall(r';([BW])\[([a-s]{2})\]', sgf)
    return hd, mv


def gtp(xy):
    return 'ABCDEFGHJKLMNOPQRST'[ord(xy[0]) - 97] + str(19 - (ord(xy[1]) - 97))


def pidx(xy):
    return (ord(xy[1]) - 97) * 19 + (ord(xy[0]) - 97)


# ---------------------------------------------------------------- game list
def build_games(seed=2026, round1=30, round2=50, max_games=15, min_games=5):
    path = os.path.join(OUT, 'games.csv')
    if os.path.exists(path):
        return pd.read_csv(path, dtype={'pid': str, 'qid': str})
    rng = np.random.default_rng(seed)
    rows = []
    for lv in LEVELS:
        d = pd.read_csv('training/train_%s.csv' % lv)
        d['hd'] = d['sgf_content'].str.extract(r'HD\[(\d+)\]')[0].fillna(0).astype(int)
        d = d[d['hd'] <= 1]
        cnt = d['player_id'].value_counts()
        players = np.array(sorted(cnt[cnt >= min_games].index))
        rng.shuffle(players)
        for rnd, ps in ((1, players[:round1]), (3, players[round1:round1 + round2])):
            for p in ps:
                g = d[d['player_id'] == p]
                g = g.iloc[rng.permutation(len(g))[:max_games]]
                for r in g.itertuples():
                    rows.append(dict(part='train%d' % (1 if rnd == 1 else 2), order=rnd, qid='', pid=str(p), rank=lv,
                                     color=r.color, sgf=r.sgf_content))
    for f, tag in (('tests/rank_prediction_test_public.csv', 'pub'), ('tests/rank_prediction_test_private.csv', 'priv')):
        d = pd.read_csv(f)
        for r in d.itertuples(index=False):
            r = r._asdict()
            for k in range(1, int(r['num_games']) + 1):
                rows.append(dict(part='test', order=2, qid=r['question_id'], pid='', rank='', color=r['color_%d' % k],
                                 sgf=r['sgf_%d' % k]))
    g = pd.DataFrame(rows).sort_values('order', kind='stable').reset_index(drop=True)
    g['gid'] = np.arange(len(g))
    g.drop(columns=['sgf']).to_csv(path, index=False)
    g[['gid', 'sgf']].to_pickle(os.path.join(OUT, 'games_sgf.pkl'))
    return g.drop(columns=['sgf'])


# ---------------------------------------------------------------- engine
class Engine:
    def __init__(self, model, cfg):
        env = os.environ.copy()
        env['PATH'] = os.pathsep.join([os.path.join(KG, 'bin'), TORCH_LIB, env.get('PATH', '')])
        exe = glob.glob(os.path.join(KG, 'bin', '**', 'katago.exe'), recursive=True)[0]
        self.p = subprocess.Popen([exe, 'analysis', '-model', model, '-config', cfg], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, cwd=KG, text=True,
                                  encoding='utf-8', bufsize=1 << 16)
        self.err = []
        threading.Thread(target=self._drain, daemon=True).start()

    def _drain(self):
        for line in self.p.stderr:
            self.err.append(line.rstrip())
            del self.err[:-50]

    def run(self, queries, expected, max_inflight=96):
        """Send queries from a thread; yield responses until every analysed turn has come back.

        【修正】KataGo 會為已排入的每個查詢預先建立所有 analyzeTurns 的工作；一次送出整批
        4,400 個查詢時引擎在 30 秒內就佔到 21 GB 記憶體，之後越跑越慢。所以同時最多只讓
        max_inflight 個查詢在引擎裡，一個做完才送下一個。
        """
        slots = threading.Semaphore(max_inflight)

        def send():
            for q in queries:
                slots.acquire()
                self.p.stdin.write(json.dumps(q) + '\n')
                self.p.stdin.flush()
        threading.Thread(target=send, daemon=True).start()
        left = dict(expected)
        while left:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError('katago exited (rc=%s): %s' % (self.p.poll(), ' | '.join(self.err[-10:])))
            r = json.loads(line)
            qid = r.get('id')
            if 'error' in r:
                log('  query %s error: %s' % (qid, r['error']))
                if left.pop(qid, None) is not None:
                    slots.release()
                yield r
                continue
            if 'warning' in r and 'turnNumber' not in r:
                log('  query %s warning: %s' % (qid, r['warning']))
                continue
            if r.get('isDuringSearch'):
                continue
            left[qid] -= 1
            if left[qid] == 0:
                del left[qid]
                slots.release()
            yield r

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=60)
        except Exception:
            self.p.kill()


def write_cfg(path, threads=128, batch=128):
    base = glob.glob(os.path.join(KG, 'bin', '**', 'analysis_example.cfg'), recursive=True)
    text = open(base[0], encoding='utf-8').read() if base else ''
    extra = {'logToStderr': 'false', 'logAllRequests': 'false', 'logAllResponses': 'false', 'logSearchInfo': 'false',
             'reportAnalysisWinratesAs': 'BLACK', 'numAnalysisThreads': str(threads),
             'numSearchThreadsPerAnalysisThread': '1', 'nnMaxBatchSize': str(batch), 'nnCacheSizePowerOfTwo': '18',
             'maxVisits': '1', 'wideRootNoise': '0.0', 'rootNumSymmetriesToSample': '1', 'nnRandomize': 'true',
             'numNNServerThreadsPerModel': '2', 'cudaUseFP16': 'auto', 'cudaUseNHWC': 'auto',
             # 每個局面只搜 1 visit，不需要 65,536 個分片的節點表（預設 2^16），改小以減少每次搜尋的 CPU 與記憶體開銷
             'nodeTableShardsPowerOfTwo': '8'}
    lines = [ln for ln in text.splitlines() if ln.split('=')[0].strip() not in extra]
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines + ['%s = %s' % kv for kv in extra.items()]) + '\n')


def base_query(qid, moves, hd):
    return {'id': qid, 'moves': [[c, gtp(xy)] for c, xy in moves], 'rules': 'chinese',
            'komi': 0.5 if hd == 1 else 7.5, 'boardXSize': 19, 'boardYSize': 19, 'maxVisits': 1}


# ---------------------------------------------------------------- chunk work
def human_chunk(eng, chunk, sgfs):
    games = []
    queries, expected = [], {}
    for gid, color in zip(chunk['gid'], chunk['color']):
        hd, mv = parse_sgf(sgfs[gid])
        turns = [t for t in range(len(mv)) if mv[t][0] == color]
        games.append((gid, mv, turns))
        for j, prof in enumerate(PROFILES):
            q = base_query('%d_%d' % (gid, j), mv, hd)
            q.update(analyzeTurns=turns, includePolicy=True, overrideSettings={'humanSLProfile': prof})
            queries.append(q)
            expected[q['id']] = len(turns)
    pos = {gid: {t: i for i, t in enumerate(turns)} for gid, _, turns in games}
    lp = {gid: np.full((len(turns), len(PROFILES)), np.nan, np.float32) for gid, _, turns in games}
    moves = {gid: mv for gid, mv, _ in games}
    n = 0
    for r in eng.run(queries, expected):
        if 'error' in r:
            continue
        gid, j = map(int, r['id'].split('_'))
        t = r['turnNumber']
        p = r['policy'][pidx(moves[gid][t][1])]
        lp[gid][pos[gid][t], j] = math.log(max(p, 1e-7))
        n += 1
    order = [g for g, _, _ in games]
    lens = np.array([len(pos[g]) for g in order])
    return n, dict(gid=np.array(order), offsets=np.concatenate([[0], np.cumsum(lens)]),
                   turns=np.concatenate([np.array(sorted(pos[g]), np.int16) for g in order]) if len(order) else np.zeros(0, np.int16),
                   lp=np.concatenate([lp[g] for g in order]).astype(np.float16))


def main_chunk(eng, chunk, sgfs):
    queries, expected, moves = [], {}, {}
    for gid in chunk['gid']:
        hd, mv = parse_sgf(sgfs[gid])
        moves[gid] = mv
        q = base_query('%d' % gid, mv, hd)
        q.update(analyzeTurns=list(range(len(mv) + 1)), includePolicy=True)
        queries.append(q)
        expected[q['id']] = len(mv) + 1
    lead = {g: np.full(len(moves[g]) + 1, np.nan, np.float32) for g in moves}
    wr = {g: np.full(len(moves[g]) + 1, np.nan, np.float32) for g in moves}
    mlp = {g: np.full(len(moves[g]), np.nan, np.float32) for g in moves}
    n = 0
    for r in eng.run(queries, expected):
        if 'error' in r:
            continue
        gid, t = int(r['id']), r['turnNumber']
        lead[gid][t] = r['rootInfo']['scoreLead']
        wr[gid][t] = r['rootInfo']['winrate']
        if t < len(moves[gid]):
            mlp[gid][t] = math.log(max(r['policy'][pidx(moves[gid][t][1])], 1e-7))
        n += 1
    order = list(chunk['gid'])
    lens = np.array([len(moves[g]) + 1 for g in order])
    return n, dict(gid=np.array(order), offsets=np.concatenate([[0], np.cumsum(lens)]),
                   lead=np.concatenate([lead[g] for g in order]), wr=np.concatenate([wr[g] for g in order]),
                   mlp=np.concatenate([np.append(mlp[g], np.nan) for g in order]).astype(np.float16))


def save(path, arrays):
    tmp = path + '.tmp.npz'
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stop-at', default='')
    ap.add_argument('--chunk', type=int, default=400)
    ap.add_argument('--max-chunks', type=int, default=0, help='testing: stop after this many new chunks')
    a = ap.parse_args()
    stop = None
    if a.stop_at:
        h, m = map(int, a.stop_at.split(':'))
        now = dt.datetime.now()
        stop = now.replace(hour=h, minute=m, second=0, microsecond=0)
        if stop <= now:
            stop += dt.timedelta(days=1)
    keep_awake()
    os.makedirs(OUT, exist_ok=True)
    set_status('running', step='game list')
    log('===== KataGo features (stop at %s) =====' % (stop or 'never'))
    games = build_games()
    sgfs = pd.read_pickle(os.path.join(OUT, 'games_sgf.pkl')).set_index('gid')['sgf'].to_dict()
    log('games: %s' % games['part'].value_counts().to_dict())
    cfg = os.path.join(KG, 'analysis_feats.cfg')
    write_cfg(cfg)
    # 【修正】KataGo 分析引擎在大量帶 overrideSettings 的查詢後記憶體一直增加、速度越來越慢
    # （第 1 批 1,414 局面/秒 → 第 9 批 380 局面/秒，引擎佔 13 GB），所以每一批都重新啟動引擎。
    chunks = [games.iloc[i:i + a.chunk] for i in range(0, len(games), a.chunk)]
    for d in ('human', 'main'):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    t_all, n_all, new_chunks = time.time(), 0, 0
    for ci, ch in enumerate(chunks):
        fh = os.path.join(OUT, 'human', 'chunk_%04d.npz' % ci)
        fm = os.path.join(OUT, 'main', 'chunk_%04d.npz' % ci)
        if os.path.exists(fh) and os.path.exists(fm):
            continue
        if stop and dt.datetime.now() >= stop:
            log('stop time reached before chunk %d/%d' % (ci, len(chunks)))
            break
        if a.max_chunks and new_chunks >= a.max_chunks:
            log('max-chunks reached')
            break
        new_chunks += 1
        t0 = time.time()
        if not os.path.exists(fh):
            eng = Engine(HUMAN, cfg)
            n1, arr = human_chunk(eng, ch, sgfs)
            eng.close()
            save(fh, arr)
        else:
            n1 = 0
        t1 = time.time()
        if not os.path.exists(fm):
            eng = Engine(MAIN, cfg)
            n2, arr = main_chunk(eng, ch, sgfs)
            eng.close()
            save(fm, arr)
        else:
            n2 = 0
        t2 = time.time()
        n_all += n1 + n2
        log('chunk %d/%d (%s, %d games): human %d pos %.0f/s, main %d pos %.0f/s, %.1f min'
            % (ci + 1, len(chunks), ch['part'].iloc[0], len(ch), n1, n1 / max(t1 - t0, 1e-6), n2,
               n2 / max(t2 - t1, 1e-6), (t2 - t0) / 60))
        set_status('running', chunk=ci + 1, chunks=len(chunks), part=ch['part'].iloc[0],
                   pos_per_s=round(n_all / (time.time() - t_all)))
    done = sum(os.path.exists(os.path.join(OUT, 'main', 'chunk_%04d.npz' % i)) for i in range(len(chunks)))
    set_status('done' if done == len(chunks) else 'paused', chunks_done=done, chunks=len(chunks))
    log('finished: %d/%d chunks' % (done, len(chunks)))


if __name__ == '__main__':
    try:
        main()
    except BaseException as e:
        import traceback
        log('FAILED: %s' % traceback.format_exc())
        set_status('failed', error=repr(e))
        raise
