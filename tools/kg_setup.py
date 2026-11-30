"""Install KataGo + networks under ./katago, smoke-test them and measure throughput.

    <env python> tools/kg_setup.py
Log: logs/kg_setup.log   Status: logs/kg_setup.status.json

Downloads (approved by the user on 2026-11-16):
  KataGo v1.18.2 Windows CUDA build (GitHub lightvector/KataGo, ~10 MB)
  b18c384nbt-humanv0.bin.gz  (KataGo Human SL network, katagotraining.org, 99 MB)
  kata1-b18c384nbt-s9996604416-d4316597426.bin.gz  (KataGo main network, katagotraining.org, ~98 MB)
CUDA / cuDNN runtime DLLs are taken from the PyTorch install of the aicup env (torch/lib).
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(HERE)
sys.path.insert(0, HERE)
from aicup_common import Logger  # noqa: E402

KG = os.path.join(HERE, 'katago')
BIN = os.path.join(KG, 'bin')
MODELS = os.path.join(KG, 'models')
STATUS = os.path.join(HERE, 'logs', 'kg_setup.status.json')
RELEASE = 'https://github.com/lightvector/KataGo/releases/download/v1.18.2/'
ZIP = 'katago-v1.18.2-cuda12.5-cudnn9.8.0-windows-x64.zip'
NETS = {
    'human': 'https://media.katagotraining.org/uploaded/networks/models_extra/b18c384nbt-humanv0.bin.gz',
    'main': 'https://media.katagotraining.org/uploaded/networks/models/kata1/kata1-b18c384nbt-s9996604416-d4316597426.bin.gz',
}
TORCH_LIB = os.path.join(sys.prefix, 'Lib', 'site-packages', 'torch', 'lib')
log = Logger(os.path.join(HERE, 'logs', 'kg_setup.log'))


def set_status(state, **kw):
    with open(STATUS, 'w', encoding='utf-8') as f:
        json.dump(dict(state=state, time=time.strftime('%Y-%m-%d %H:%M:%S'), **kw), f, ensure_ascii=False)


def download(url, dst):
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        log('already have %s (%.1f MB)' % (os.path.basename(dst), os.path.getsize(dst) / 1e6))
        return
    tmp = dst + '.part'
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (aicup2026 setup)'})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, 'wb') as f:
        total = int(r.headers.get('Content-Length', 0))
        done = 0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            done += len(b)
    if total and done != total:
        raise IOError('%s: got %d of %d bytes' % (url, done, total))
    os.replace(tmp, dst)
    log('downloaded %s  %.1f MB in %.0f s' % (os.path.basename(dst), done / 1e6, time.time() - t0))


def kg_env():
    env = os.environ.copy()
    env['PATH'] = os.pathsep.join([BIN, TORCH_LIB, env.get('PATH', '')])
    return env


def katago_exe():
    exe = glob.glob(os.path.join(BIN, '**', 'katago.exe'), recursive=True)
    if not exe:
        raise FileNotFoundError('katago.exe not found under %s' % BIN)
    return exe[0]


def write_config(path, threads, batch):
    base = glob.glob(os.path.join(BIN, '**', 'analysis_example.cfg'), recursive=True)
    text = open(base[0], encoding='utf-8').read() if base else ''
    extra = {
        'logToStderr': 'false', 'logAllRequests': 'false', 'logAllResponses': 'false', 'logSearchInfo': 'false',
        'reportAnalysisWinratesAs': 'BLACK', 'numAnalysisThreads': str(threads), 'numSearchThreadsPerAnalysisThread': '1',
        'nnMaxBatchSize': str(batch), 'nnCacheSizePowerOfTwo': '20', 'maxVisits': '1', 'wideRootNoise': '0.0',
        'rootNumSymmetriesToSample': '1', 'nnRandomize': 'true', 'numNNServerThreadsPerModel': '2',
        'cudaUseFP16': 'auto', 'cudaUseNHWC': 'auto',
    }
    lines = [ln for ln in text.splitlines() if ln.split('=')[0].strip() not in extra]
    lines += ['%s = %s' % kv for kv in extra.items()]
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def sgf_moves(sgf):
    import re
    out = []
    for c, xy in re.findall(r';([BW])\[([a-s]{2})\]', sgf):
        x, y = ord(xy[0]) - 97, ord(xy[1]) - 97
        out.append([c, 'ABCDEFGHJKLMNOPQRST'[x] + str(19 - y)])
    return out


class Engine:
    """Minimal KataGo analysis-engine client (JSON lines over stdin/stdout)."""

    def __init__(self, model, cfg, human_profile=None):
        args = [katago_exe(), 'analysis', '-model', model, '-config', cfg]
        self.p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  env=kg_env(), cwd=KG, text=True, encoding='utf-8', bufsize=1)
        self.err = []
        threading.Thread(target=self._drain, daemon=True).start()

    def _drain(self):
        for line in self.p.stderr:
            self.err.append(line.rstrip())

    def send(self, q):
        self.p.stdin.write(json.dumps(q) + '\n')
        self.p.stdin.flush()

    def recv(self):
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError('katago exited (rc=%s): %s' % (self.p.poll(), '\n'.join(self.err[-20:])))
        return json.loads(line)

    def close(self):
        try:
            self.p.stdin.close()
            self.p.wait(timeout=60)
        except Exception:
            self.p.kill()


def bench(name, model, cfg, games, profile=None, turns='target'):
    eng = Engine(model, cfg)
    queries = []
    for i, (sgf, color) in enumerate(games):
        mv = sgf_moves(sgf)
        if turns == 'target':
            at = [t for t in range(len(mv)) if mv[t][0] == color]
        else:
            at = list(range(len(mv) + 1))
        q = {'id': '%s_%d' % (name, i), 'moves': mv, 'rules': 'chinese', 'komi': 7.5, 'boardXSize': 19,
             'boardYSize': 19, 'analyzeTurns': at, 'maxVisits': 1, 'includePolicy': profile is not None}
        if profile:
            q['overrideSettings'] = {'humanSLProfile': profile}
        queries.append(q)
    n_q = len(queries)
    expected = sum(len(q['analyzeTurns']) for q in queries)
    t0 = time.time()
    threading.Thread(target=lambda: [eng.send(q) for q in queries], daemon=True).start()   # never block on stdout
    got, sample = 0, None
    while got < expected:
        r = eng.recv()
        if 'error' in r:
            raise RuntimeError('query error: %s' % r)
        got += 1
        if sample is None:
            sample = r
    dt = time.time() - t0
    eng.close()
    log('%s: %d games, %d positions in %.1f s -> %.0f positions/s' % (name, n_q, expected, dt, expected / dt))
    keys = sorted(sample.keys())
    log('  sample response keys: %s' % keys)
    if profile:
        pol = sample.get('policy')
        log('  policy length %s, sum %.3f' % (len(pol), sum(x for x in pol if x > 0)))
    else:
        log('  rootInfo: %s' % {k: sample['rootInfo'].get(k) for k in ('winrate', 'scoreLead', 'visits')})
    return expected / dt


def main():
    os.makedirs(BIN, exist_ok=True)
    os.makedirs(MODELS, exist_ok=True)
    set_status('running', step='download')
    log('===== KataGo setup =====')
    zpath = os.path.join(KG, ZIP)
    download(RELEASE + ZIP, zpath)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(BIN)
    log('extracted: %s' % sorted(os.path.relpath(p, BIN) for p in glob.glob(os.path.join(BIN, '**', '*'), recursive=True))[:40])
    for k, u in NETS.items():
        download(u, os.path.join(MODELS, os.path.basename(u)))
    exe = katago_exe()
    r = subprocess.run([exe, 'version'], capture_output=True, text=True, env=kg_env(), cwd=KG, timeout=120)
    log('katago version rc=%s: %s %s' % (r.returncode, r.stdout.strip()[:300], r.stderr.strip()[:500]))
    if r.returncode != 0:
        raise RuntimeError('katago.exe does not start (rc=%s); probably a missing CUDA/cuDNN DLL' % r.returncode)
    set_status('running', step='smoke test')
    cfg = os.path.join(KG, 'analysis.cfg')
    write_config(cfg, threads=64, batch=64)
    import pandas as pd
    df = pd.read_csv('training/train_1D.csv', nrows=400)
    games = list(zip(df['sgf_content'], df['color']))
    human = os.path.join(MODELS, os.path.basename(NETS['human']))
    main_net = os.path.join(MODELS, os.path.basename(NETS['main']))
    res = {}
    res['human_rank_5k_bs64'] = bench('human_5k', human, cfg, games[:40], profile='rank_5k')
    res['main_bs64'] = bench('main', main_net, cfg, games[:40], turns='all')
    for threads, batch in ((128, 128), (256, 256)):
        cfg2 = os.path.join(KG, 'analysis_t%d.cfg' % threads)
        write_config(cfg2, threads=threads, batch=batch)
        res['human_rank_5k_bs%d' % batch] = bench('human_5k_t%d' % threads, human, cfg2, games[40:160], profile='rank_5k')
    set_status('done', positions_per_s={k: round(v) for k, v in res.items()})
    log('done: %s' % res)


if __name__ == '__main__':
    try:
        main()
    except BaseException as e:
        import traceback
        log('FAILED: %s' % traceback.format_exc())
        set_status('failed', error=repr(e))
        raise
