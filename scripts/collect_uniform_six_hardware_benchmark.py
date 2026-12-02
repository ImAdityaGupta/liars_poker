"""Local bounded benchmark coordinator; stop only this task's two rentals."""
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from scripts.cfr69_machine_benchmark_vast import call,rows

DEST=Path('artifacts/pbs_uniform_six_20261129/hardware_results')
HOSTS={63232151:('84.216.160.221',40007),63232169:('108.7.77.216',52116),63234042:('66.189.182.26',53613)}
KEY=Path.home()/'.ssh/arena_key'

def run(instance, collect_only=False):
    host,port=HOSTS[instance];folder=DEST/str(instance);folder.mkdir(parents=True,exist_ok=True)
    ssh=['ssh','-F','NUL','-i',str(KEY),'-o','IdentitiesOnly=yes','-o','BatchMode=yes',
         '-o','ConnectTimeout=15','-o','ServerAliveInterval=20','-p',str(port),f'root@{host}']
    receipt=json.loads((folder/'receipt.json').read_text()) if collect_only and (folder/'receipt.json').exists() else dict(instance=instance,started=time.time())
    (folder/'receipt.json').write_text(json.dumps(receipt))
    try:
        command=('cd /root/liars_poker && '
          'env LD_LIBRARY_PATH=/lib/x86_64-linux-gnu:/usr/local/nvidia/lib64:/usr/local/cuda/lib64 '
          'timeout 35m /venv/main/bin/python -u -m scripts.run_uniform_six_hardware_benchmark '
          '> /root/hardware_benchmark.log 2>&1')
        if not collect_only:
            with (folder/'ssh.log').open('wb') as log:
                p=subprocess.run(ssh+[command],stdout=log,stderr=subprocess.STDOUT,timeout=2250)
            receipt['benchmark_exit']=p.returncode
        # The archive contains summaries/logs and small root traces, never
        # the120GiB transient state or the large exported early-policy pages.
        command=('cd /root/liars_poker && /venv/main/bin/python -m scripts.pack_uniform_six_hardware_result')
        packed=subprocess.run(ssh+[command],capture_output=True,text=True,timeout=90,check=True)
        meta=json.loads(packed.stdout.strip().splitlines()[-1]);receipt['archive']=meta
        archive=folder/'results.tar.gz'
        subprocess.run(['scp','-F','NUL','-i',str(KEY),'-o','IdentitiesOnly=yes','-o','BatchMode=yes',
            '-P',str(port),f'root@{host}:/root/hardware-results.tar.gz',str(archive)],check=True,timeout=180)
        digest=hashlib.file_digest(archive.open('rb'),'sha256').hexdigest()
        assert digest==meta['sha256'],'Archive hash mismatch'
        with tarfile.open(archive) as tar:tar.extractall(folder/'results',filter='data')
        receipt['download_verified']=True
        print(json.dumps(dict(instance=instance,archive_verified=True,benchmark_exit=receipt.get('benchmark_exit'))),flush=True)
    except BaseException as error:
        receipt['error']=str(error);print(json.dumps(dict(instance=instance,error=str(error))),flush=True)
    finally:
        # The user explicitly authorized only short benchmark rentals.
        # Stop even on failed validation; their disks retain any missing logs.
        import shutil
        for attempt in range(3):
            p=subprocess.run([shutil.which('vastai'),'stop','instance',str(instance)],
                             capture_output=True,text=True,timeout=90)
            if p.returncode==0:break
            time.sleep(5)
        receipt['stop_requested']=p.returncode==0;receipt['finished']=time.time()
        (folder/'receipt.json').write_text(json.dumps(receipt,indent=2))
        print(json.dumps(dict(instance=instance,stop_requested=receipt['stop_requested'])),flush=True)

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--instances',type=int,nargs='+',required=True,choices=list(HOSTS));p.add_argument('--collect-only',action='store_true');a=p.parse_args()
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(lambda i:run(i,a.collect_only),a.instances))
    status=[{k:r.get(k) for k in ('id','actual_status','dph_total')} for r in rows(call('show','instances')) if r['id'] in a.instances]
    print(json.dumps(status),flush=True)

if __name__=='__main__':main()
