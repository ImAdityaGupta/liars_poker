"""Parallel bounded-memory archive transfer through Vast's faster SSH proxy."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import threading
import time

OUT=Path('/root/liars_poker/archive_receipts/showdown_migration_20261030')
SOURCE=OUT/'showdown_migration.tar.zst'
TARGET='/root/showdown_migration/proxy.tar.zst.partial'
SSH=['ssh','-i','/root/.ssh/showdown_migration_20261030','-p','29368','-o','BatchMode=yes',
     '-o','StrictHostKeyChecking=accept-new','-o','ConnectTimeout=30',
     '-o','ServerAliveInterval=15','-o','ServerAliveCountMax=4','root@ssh3.vast.ai']

if __name__=='__main__':
    meta=json.loads((OUT/'result.json').read_text());size=meta['bytes']
    path=OUT/'proxy_progress_32.json'
    state=json.loads(path.read_text()) if path.exists() else dict(sha256=meta['sha256'],bytes=size,
        ranges=[dict(start=size*i//32,end=size*(i+1)//32,done=False,sent=0) for i in range(32)])
    assert state['sha256']==meta['sha256']
    lock=threading.Lock();connecting=threading.Semaphore(6);start=time.time()
    def save():
        state.update(updated_unix=time.time(),sent_bytes=sum(r['sent'] for r in state['ranges']),
                     elapsed_s=time.time()-start)
        tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2));os.replace(tmp,path)
    def one(i):
        r=state['ranges'][i]
        if r['done']:return
        for attempt in range(12):
            r['sent']=0
            command=f'dd of={TARGET} bs=1048576 oflag=seek_bytes seek={r["start"]} conv=notrunc status=none'
            with (OUT/f'proxy_{i}.log').open('ab') as log, SOURCE.open('rb') as source:
                source.seek(r['start']);remaining=r['end']-r['start']
                connecting.acquire();held=True
                child=subprocess.Popen(SSH+[command],stdin=subprocess.PIPE,stdout=log,stderr=log)
                try:
                    while remaining:
                        block=source.read(min(1024*1024,remaining));assert block
                        child.stdin.write(block);remaining-=len(block);r['sent']+=len(block)
                        if held:
                            connecting.release();held=False
                        if r['sent']%(8*2**20)==0:
                            with lock:save()
                    child.stdin.close()
                    if child.wait()==0:
                        r['done']=True
                        with lock:save()
                        return
                except BrokenPipeError:
                    pass
                finally:
                    if held:connecting.release()
                    if child.poll() is None:child.kill()
                    child.wait()
            time.sleep(5)
        raise RuntimeError(f'Range {i} transfer failed')
    save()
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        list(pool.map(one,range(32)))
    subprocess.run(SSH+['touch /root/showdown_migration/proxy.complete'],check=True)
    state['status']='complete';save()
