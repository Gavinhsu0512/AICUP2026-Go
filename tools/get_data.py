"""Homework step 1 (data): official training set v1.1 -> training/ (10 CSV files).

Source: https://github.com/AILAB-NDHU/aicup2026-go-dataset/releases/tag/v1.1
(the AIdea announcement of 2026/11/02: v1.1 adds the handicap property HD[n]).
Downloads the archive, checks the published SHA-256, extracts it, checks row counts.

Log: logs/get_data.log   Status: logs/get_data.status.json
"""
import hashlib
import json
import os
import tarfile
import time
import urllib.request

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOGS = os.path.join(HERE, 'logs')
os.makedirs(LOGS, exist_ok=True)
LOG = os.path.join(LOGS, 'get_data.log')
STATUS = os.path.join(LOGS, 'get_data.status.json')

URL = ('https://github.com/AILAB-NDHU/aicup2026-go-dataset/releases/download/v1.1/'
       'aicup2026_go_training_v1.1.tar.xz')
SHA256 = 'e0880a3e8723f776e931ecce7fbc09eace9a0dd42b18a1d8ebac4a1628d2395e'
LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']


def log(msg):
    line = '[%s] %s' % (time.strftime('%Y-%m-%d %H:%M:%S'), msg)
    print(line, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def set_status(state, **kw):
    with open(STATUS, 'w', encoding='utf-8') as f:
        json.dump(dict(state=state, time=time.strftime('%Y-%m-%d %H:%M:%S'), **kw), f, ensure_ascii=False)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def download(url, dest):
    tmp = dest + '.part'
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, 'wb') as f:
        total = int(r.headers.get('Content-Length') or 0)
        done, next_mark, t0 = 0, 0.1, time.time()
        for chunk in iter(lambda: r.read(1 << 20), b''):
            f.write(chunk)
            done += len(chunk)
            if total and done / total >= next_mark:
                log('  %3.0f%%  %.0f / %.0f MB  %.0f s' % (100 * done / total, done / 1e6, total / 1e6, time.time() - t0))
                next_mark += 0.1
    os.replace(tmp, dest)


def count_rows(path):
    n = 0
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            n += chunk.count(b'\n')
    return n - 1  # header


def main():
    set_status('running', step='download')
    os.makedirs(os.path.join(HERE, 'data'), exist_ok=True)
    dest = os.path.join(HERE, 'data', os.path.basename(URL))
    if not (os.path.exists(dest) and sha256(dest) == SHA256):
        log('downloading ' + URL)
        download(URL, dest)
    digest = sha256(dest)
    log('SHA-256 %s (%s)' % (digest, 'OK' if digest == SHA256 else 'MISMATCH'))
    if digest != SHA256:
        raise RuntimeError('SHA-256 mismatch')

    set_status('running', step='extract')
    root = os.path.realpath(HERE)
    with tarfile.open(dest, 'r:xz') as tar:
        members = []
        for m in tar.getmembers():
            target = os.path.realpath(os.path.join(root, m.name))
            if not target.startswith(root + os.sep) or not (m.isfile() or m.isdir()):
                raise RuntimeError('unexpected archive member: %s' % m.name)
            members.append(m)
        log('extracting %d members to %s' % (len(members), root))
        try:
            tar.extractall(root, members=members, filter='data')
        except TypeError:  # Python without extraction filters
            tar.extractall(root, members=members)

    set_status('running', step='verify')
    rows = {}
    for lv in LEVELS:
        p = os.path.join(HERE, 'training', 'train_%s.csv' % lv)
        rows[lv] = count_rows(p)
        log('  training/train_%s.csv  %d rows  %.0f MB' % (lv, rows[lv], os.path.getsize(p) / 1e6))
    bad = {k: v for k, v in rows.items() if v != 100000}
    if bad:
        raise RuntimeError('unexpected row counts: %s' % bad)
    set_status('done', rows=rows, sha256=digest)
    log('done: 10 files x 100,000 rows')


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        log('FAILED: %r' % e)
        set_status('failed', error=repr(e))
        raise
