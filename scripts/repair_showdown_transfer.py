"""Resume a partial migration by verified 8MiB chunks, with four SSH senders."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
import time

OUT=Path('/root/liars_poker/archive_receipts/showdown_migration_20261030')
SOURCE=OUT/'showdown_migration.tar.zst'
TARGET=Path('/root/showdown_migration/proxy.tar.zst.partial')
SIZE=7942425872
BLOCK=8*2**20
SSH=['ssh','-i','/root/.ssh/showdown_migration_20261030','-p','29368','-o','BatchMode=yes',
     '-o','ConnectTimeout=20','-o','ServerAliveInterval=10','-o','ServerAliveCountMax=3','root@ssh3.vast.ai']

def chunks(path):
    result=[]
    with path.open('rb') as f:
        for start in range(0,SIZE,BLOCK):
            f.seek(start);data=f.read(min(BLOCK,SIZE-start))
            result.append(dict(start=start,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['inventory','send']);a=p.parse_args()
    if a.action=='inventory':
        (TARGET.parent/'received_chunks.json').write_text(json.dumps(chunks(TARGET)))
        print('Partial archive chunk inventory complete',flush=True)
    else:
        expected=chunks(SOURCE)
        remote=subprocess.run(SSH+['cat /root/showdown_migration/received_chunks.json'],capture_output=True,check=True,text=True)
        received=json.loads(remote.stdout)
        path=OUT/'repair_progress.json'
        if path.exists():
            state=json.loads(path.read_text());assert state['bytes']==SIZE
        else:
            state=dict(bytes=SIZE,done=[x==y for x,y in zip(expected,received)])
        assert len(state['done'])==len(expected)
        lock=threading.Lock();start=time.time()
        def save():
            state.update(completed_bytes=sum(c['bytes'] for c,done in zip(expected,state['done']) if done),
                         updated_unix=time.time(),elapsed_s=time.time()-start)
            tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(state));os.replace(tmp,path)
        def one(i):
            if state['done'][i]:return
            item=expected[i]
            # Reuse one authenticated connection per worker. Each small chunk
            # still gets an acknowledged completion before its progress is saved.
            connection=SSH[:-1]+['-o','ControlMaster=auto','-o','ControlPersist=600',
                '-o','ControlPath=/tmp/showdown-migrate-'+threading.current_thread().name]+SSH[-1:]
            with SOURCE.open('rb') as f:
                f.seek(item['start']);data=f.read(item['bytes'])
            command=f'dd of={TARGET} bs=1048576 iflag=fullblock oflag=seek_bytes seek={item["start"]} conv=notrunc status=none'
            for attempt in range(12):
                try:
                    result=subprocess.run(connection+[command],input=data,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=120)
                    if result.returncode==0:
                        with lock:
                            state['done'][i]=True;save()
                        return
                except subprocess.TimeoutExpired:
                    pass
                time.sleep(5)
            raise RuntimeError(f'Chunk {i} failed; confirmed chunks retained')
        save();print(json.dumps(dict(reused_bytes=state['completed_bytes'],total_bytes=SIZE)),flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(one,range(len(expected))))
        subprocess.run(SSH+['touch /root/showdown_migration/proxy.complete'],check=True)
        state['status']='complete';save()
