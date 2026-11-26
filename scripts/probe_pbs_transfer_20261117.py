"""Small bounded-memory transport probes, without touching research files."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import subprocess
import time

p=argparse.ArgumentParser();p.add_argument('--source',action='store_true');a=p.parse_args()
key=Path('/root/.ssh/pbs_migration_20261117') if a.source else Path.home()/'.ssh/arena_key'
base=['ssh','-i',str(key),'-o','BatchMode=yes','-o','StrictHostKeyChecking=accept-new','-o','ConnectTimeout=10']
targets=[('direct','154.64.230.67',20579,'write'),('proxy','ssh7.vast.ai',25136,'write')] if a.source else [
    ('source_download','179.255.127.236',41237,'read'),('destination_upload','154.64.230.67',20579,'write')]

def test(target):
    tag,host,port,mode=target;start=time.perf_counter();size=16*2**20
    command='dd of=/dev/null bs=1048576 status=none' if mode=='write' else 'dd if=/dev/zero bs=1048576 count=16 status=none'
    try:
        result=subprocess.run(base+['-p',str(port),'root@'+host,command],input=bytes(size) if mode=='write' else None,
            stdout=subprocess.PIPE if mode=='read' else subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=35)
        elapsed=time.perf_counter()-start
        row=dict(route=tag,seconds=elapsed,mib_s=16/elapsed,code=result.returncode,
                 received=len(result.stdout or b''),error=result.stderr.decode(errors='replace')[-300:])
    except subprocess.TimeoutExpired:row=dict(route=tag,seconds=time.perf_counter()-start,timed_out=True)
    print(json.dumps(row),flush=True)

with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(test,targets))
