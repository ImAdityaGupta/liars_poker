"""Parallel bounded-pipe transfer of a verified archive over the faster proxy."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT=Path('/root/pbs_active_transfer_20261117')
SOURCE=ROOT/'pbs_migration_20261117.tar.zst'
SIZE=SOURCE.stat().st_size
SSH=['ssh','-i','/root/.ssh/pbs_migration_20261117','-p','25136',
     '-o','BatchMode=yes','-o','StrictHostKeyChecking=accept-new','-o','ConnectTimeout=20',
     '-o','ServerAliveInterval=20','-o','ServerAliveCountMax=4','root@54.82.210.84']
lock=threading.Lock()

def main():
    progress=ROOT/'parallel_progress.json'
    state=json.loads(progress.read_text()) if progress.exists() else dict(size=SIZE,done=[])
    assert state['size']==SIZE
    started=time.time();initial=sum(min(64*2**20,SIZE-i*64*2**20) for i in state['done'])
    for attempt in range(5):
        if subprocess.run(SSH+['mkdir -p /root/pbs_active_transfer_20261117']).returncode==0:break
        time.sleep(3)
    else:raise RuntimeError('Transfer proxy unavailable')
    def one(i):
        if i in state['done']:return
        offset=i*64*2**20;count=min(64*2**20,SIZE-offset)
        for attempt in range(4):
            with (ROOT/f'part_{i:03}.log').open('ab') as errors:
                reader=subprocess.Popen(['dd',f'if={SOURCE}','bs=1048576','iflag=skip_bytes,count_bytes',
                    f'skip={offset}',f'count={count}','status=none'],stdout=subprocess.PIPE,stderr=errors)
                writer=subprocess.Popen(SSH+[f'dd of={SOURCE} bs=1048576 oflag=seek_bytes seek={offset} conv=notrunc status=none'],
                    stdin=reader.stdout,stdout=subprocess.DEVNULL,stderr=errors)
                reader.stdout.close()
                try:
                    rc=writer.wait(timeout=240);rr=reader.wait(timeout=10)
                    if rc==0 and rr==0:
                        with lock:
                            state['done'].append(i)
                            have=sum(min(64*2**20,SIZE-j*64*2**20) for j in state['done'])
                            state.update(completed_bytes=have,rate_mib_s=(have-initial)/max(1,time.time()-started)/2**20,
                                         utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
                            temp=progress.with_suffix('.tmp');temp.write_text(json.dumps(state));os.replace(temp,progress)
                        return
                except subprocess.TimeoutExpired:pass
                finally:
                    for proc in (reader,writer):
                        if proc.poll() is None:proc.kill()
                        proc.wait()
            time.sleep(3)
        raise RuntimeError(f'Archive chunk {i} failed')
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(one,range((SIZE+64*2**20-1)//(64*2**20))))
    subprocess.run(['scp','-i','/root/.ssh/pbs_migration_20261117','-P','25136','-o','BatchMode=yes',
        str(ROOT/'pbs_migration_20261117.tar.receipt.json'),str(ROOT/'migrate_pbs_research_20261117.py'),
        'root@54.82.210.84:'+str(ROOT)+'/'],check=True)
    subprocess.run(SSH+['/venv/main/bin/python /root/pbs_active_transfer_20261117/migrate_pbs_research_20261117.py extract /root/pbs_active_transfer_20261117/pbs_migration_20261117.tar.zst'],check=True)
    print(json.dumps(dict(complete=True,seconds=time.time()-started)),flush=True)

if __name__=='__main__':
    if '--launch' in sys.argv:
        with (ROOT/'parallel_worker.log').open('a') as f:
            p=subprocess.Popen([sys.executable,'-u',__file__],stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(pid=p.pid)))
    else:main()
