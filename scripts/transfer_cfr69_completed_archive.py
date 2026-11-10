"""Bounded-memory, resumable SSH downloads into one file, with a disk reserve."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'artifacts/cfr69_completed_archive_20261027'
BLOCK = 1024**2

def save(path, value):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, indent=2))
    os.replace(temp, path)

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(BLOCK), b''):
            h.update(data)
    return h.hexdigest()

def prepare():
    plan = json.loads((OUT/'plan.json').read_text())
    found = {}
    for entries in plan['groups'].values():
        for entry in entries:
            p = ROOT/entry['path']
            if p.is_file() and p.stat().st_size == entry['bytes']:
                found[entry['path']] = dict(bytes=entry['bytes'], sha256=digest(p))
    save(OUT/'existing_local.json', found)
    print(json.dumps(dict(existing_files=len(found), existing_bytes=sum(x['bytes'] for x in found.values()),
                         free_bytes=shutil.disk_usage(OUT).free)), flush=True)

def download(workers, reserve_gib, limit_gib, ssh_host='175.155.64.241', ssh_port=19239, known_hosts=None):
    index = json.loads((OUT/'index.json').read_text())
    bundles = index['bundles']
    total = sum(x['bytes'] for x in bundles)
    if total > limit_gib * 1024**3:
        raise RuntimeError(f'Archive size {total/1024**3:.2f} GiB exceeds explicit cap {limit_gib}')
    remaining = sum(x['bytes'] for x in bundles if not (OUT/(Path(x['archive']).name+'.verified.json')).exists())
    if shutil.disk_usage(OUT).free - remaining < reserve_gib*1024**3:
        raise RuntimeError('Insufficient space to preserve laptop reserve; no downloads started')
    ssh = ['ssh', '-i', str(Path.home()/'.ssh/arena_key'), '-o', 'BatchMode=yes',
           '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=6',
           '-o', 'ConnectTimeout=20', '-p', str(ssh_port), 'root@'+ssh_host]
    if known_hosts is not None:
        ssh[1:1] = ['-o', 'UserKnownHostsFile='+str(known_hosts)]
    start = time.time()
    for meta in bundles:
        name = Path(meta['archive']).name
        target = OUT/name
        verified = OUT/(name+'.verified.json')
        partial = OUT/(name+'.partial')
        planpath = OUT/(name+'.ranges.json')
        if verified.exists():
            record = json.loads(verified.read_text())
            if record['sha256'] != meta['sha256'] or not target.exists() or target.stat().st_size != meta['bytes']:
                raise RuntimeError('Previously verified file changed')
            continue
        if target.exists():
            raise RuntimeError('Unverified final file exists; inspect before replacing')
        if planpath.exists():
            plan = json.loads(planpath.read_text())
            if plan['sha256'] != meta['sha256'] or not partial.exists():
                raise RuntimeError('Resume identity mismatch')
        else:
            if partial.exists():
                raise RuntimeError('Untracked partial file exists')
            edges = [meta['bytes']*i//workers for i in range(workers+1)]
            plan = dict(sha256=meta['sha256'], bytes=meta['bytes'],
                        ranges=[dict(start=a, end=b, have=0) for a,b in zip(edges,edges[1:])])
            with partial.open('xb') as stream:
                stream.truncate(meta['bytes'])
            save(planpath, plan)
        lock = threading.Lock()
        def publish():
            save(planpath, plan)
            save(OUT/'transfer_progress.json', dict(status='downloading', archive=name,
                 completed_bytes=sum(x['have'] for x in plan['ranges']), total_bytes=meta['bytes'],
                 elapsed=time.time()-start, free_bytes=shutil.disk_usage(OUT).free, updated=time.time()))
        def fetch(i):
            item = plan['ranges'][i]
            needed = item['end']-item['start']
            for attempt in range(4):
                if item['have'] == needed:
                    return
                command = f'dd if={shlex.quote(meta["archive"])} bs=1048576 iflag=skip_bytes,count_bytes skip={item["start"]+item["have"]} count={needed-item["have"]} status=none'
                with (OUT/f'{name}.ssh_{i}.log').open('ab') as errors, partial.open('r+b') as output:
                    output.seek(item['start']+item['have'])
                    process = subprocess.Popen(ssh+[command], stdout=subprocess.PIPE, stderr=errors)
                    try:
                        since = 0
                        while True:
                            data = process.stdout.read(BLOCK)
                            if not data:
                                break
                            if len(data) > needed-item['have']:
                                raise RuntimeError('Remote range exceeded expected size')
                            if shutil.disk_usage(OUT).free < reserve_gib*1024**3:
                                raise RuntimeError('Laptop disk reserve reached')
                            output.write(data)
                            item['have'] += len(data)
                            since += len(data)
                            if since >= 8*BLOCK:
                                output.flush()
                                with lock:
                                    publish()
                                since = 0
                        output.flush()
                        os.fsync(output.fileno())
                        code = process.wait()
                    except BaseException:
                        process.kill()
                        process.wait()
                        raise
                with lock:
                    publish()
                if code == 0 and item['have'] == needed:
                    return
                print(json.dumps(dict(retry=attempt+1, archive=name, range=i, code=code)), flush=True)
            raise RuntimeError(f'Range {i} incomplete; partial file retained for resume')
        publish()
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(fetch, range(len(plan['ranges']))))
        save(OUT/'transfer_progress.json', dict(status='verifying', archive=name, updated=time.time()))
        actual = digest(partial)
        if actual != meta['sha256'] or partial.stat().st_size != meta['bytes']:
            raise RuntimeError('Download SHA-256 mismatch; partial retained')
        os.replace(partial, target)
        save(verified, dict(bytes=meta['bytes'], sha256=actual, verified=time.time(),
                           method='Streaming SHA-256; archive not extracted'))
        print(json.dumps(dict(complete=name, bytes=meta['bytes'], sha256=actual)), flush=True)
    save(OUT/'transfer_progress.json', dict(status='complete', bytes=total,
         free_bytes=shutil.disk_usage(OUT).free, seconds=time.time()-start, updated=time.time()))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--reserve-gib', type=float, default=10)
    parser.add_argument('--limit-gib', type=float, default=8.5)
    parser.add_argument('--wait-for', help='Wait for a verified first bundle before continuing the queue')
    args = parser.parse_args()
    if args.wait_for:
        if Path(args.wait_for).name != args.wait_for:
            raise ValueError('Expected a local marker filename')
        print(json.dumps(dict(waiting_for=args.wait_for)), flush=True)
        while not (OUT/args.wait_for).exists():
            time.sleep(10)
        time.sleep(2)
    if args.prepare:
        prepare()
    else:
        download(args.workers, args.reserve_gib, args.limit_gib)

if __name__ == '__main__':
    main()
