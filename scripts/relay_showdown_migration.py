"""Relay archive ranges through SSH pipes, without storing archive bytes locally."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import threading
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/showdown_migration_20261030'
SOURCE='/root/liars_poker/archive_receipts/showdown_migration_20261030/showdown_migration.tar.zst'
TARGET='/root/showdown_migration/relay.tar.zst.partial'
SIZE=7942425872
DIGEST='57dd8e08a57629aac14ac950ba7bde209d76d88a41573a2f755a6c2cf0b8d011'
BASE=['ssh','-i',str(Path.home()/'.ssh/arena_key'),'-o','BatchMode=yes',
      '-o','ConnectTimeout=30','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=4']
SRC=BASE+['-p','60921','root@180.70.178.129']
DST=BASE+['-p','41237','root@179.255.115.6']

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/'relay_progress.json'
    state=json.loads(path.read_text()) if path.exists() else dict(sha256=DIGEST,bytes=SIZE,ranges=[dict(start=SIZE*i//8,end=SIZE*(i+1)//8,have=0) for i in range(8)])
    assert state['sha256']==DIGEST
    lock=threading.Lock();start=time.time();initial=sum(r['have'] for r in state['ranges'])
    def save():
        state.update(updated_unix=time.time(),completed_bytes=sum(r['have'] for r in state['ranges']),
                     rate_mib_s=(sum(r['have'] for r in state['ranges'])-initial)/max(1,time.time()-start)/2**20)
        tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2));os.replace(tmp,path)
    def one(i):
        r=state['ranges'][i]
        for attempt in range(10):
            remaining=r['end']-r['start']-r['have']
            if not remaining:return
            offset=r['start']+r['have']
            with (OUT/f'relay_{i}.log').open('ab') as errors:
                reader=subprocess.Popen(SRC+[f'dd if={SOURCE} bs=1048576 iflag=skip_bytes,count_bytes skip={offset} count={remaining} status=none'],stdout=subprocess.PIPE,stderr=errors)
                writer=subprocess.Popen(DST+[f'dd of={TARGET} bs=1048576 oflag=seek_bytes seek={offset} conv=notrunc status=none'],stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=errors)
                sent=0
                try:
                    while True:
                        block=reader.stdout.read(1024*1024)
                        if not block:break
                        writer.stdin.write(block);sent+=len(block)
                    writer.stdin.close()
                    rc1=reader.wait();rc2=writer.wait()
                    if rc1==0 and rc2==0 and sent==remaining:
                        r['have']+=sent
                        with lock:save()
                        return
                except (BrokenPipeError,OSError):
                    pass
                finally:
                    for child in (reader,writer):
                        if child.poll() is None:child.kill()
                        child.wait()
            time.sleep(5)
        raise RuntimeError(f'Range {i} failed; completed ranges retained')
    save()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(one,range(8)))
    state['status']='transferred_pending_remote_hash';save()
    print(json.dumps(state),flush=True)

if __name__=='__main__':main()
