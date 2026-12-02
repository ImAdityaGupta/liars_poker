"""Narrow transfer helpers for the authorized December 1 production migration."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import time

BASE=Path('/root/liars_poker/artifacts/pbs_uniform_six_20261129')
TAG='production_uniform6_fixed10m_20261130'
WORK=BASE/'migration_1tb_20261201'

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['key','authorize','pull','inspect','monitor','history','verify-history','receipts'])
    a=p.parse_args();WORK.mkdir(parents=True,exist_ok=True)
    key=WORK/'transfer_key'
    if a.action=='key':
        if not key.exists():subprocess.run(['ssh-keygen','-q','-t','ed25519','-N','','-f',str(key),'-C','pbs-migration-63415361'],check=True)
        print(key.with_suffix('.pub').read_text().strip())
    elif a.action=='authorize':
        public=(WORK/'destination.pub').read_text().strip()
        if not public.startswith('ssh-ed25519 ') or '\n' in public:raise ValueError('Invalid public key')
        auth=Path('/root/.ssh/authorized_keys');text=auth.read_text()
        if public not in text:
            with auth.open('a') as f:f.write('\nrestrict,command="/usr/bin/rrsync -ro /root/liars_poker" '+public+'\n')
        print('Temporary read-only, repository-scoped transfer key authorized.')
    elif a.action=='monitor':
        with (WORK/'dashboard.log').open('ab',buffering=0) as log:
            child=subprocess.Popen(['/venv/main/bin/python','-m','scripts.monitor_pbs_six','--port','18814'],
                cwd='/root/liars_poker',stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
        print(json.dumps(dict(pid=child.pid)))
    elif a.action in ('pull','history'):
        dest=BASE/TAG;dest.mkdir(parents=True,exist_ok=True)
        command=['rsync','-aHz','--compress-choice=zstd','--compress-level=1','--partial','--append-verify','--info=progress2',
                 '--exclude=restart/update_00002478_1796078456064603386/',
                 '--exclude=frames.bin',
                 '--exclude=policy_*/',
                 '-e',f'ssh -i {key} -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=accept-new -p 40084',
                 f'root@84.216.160.221:artifacts/pbs_uniform_six_20261129/{TAG}/',str(dest)+'/']
        prefix='transfer'
        if a.action=='history':
            prefix='historical_transfer'
            command=[x for x in command if not x.startswith('--exclude=')]
            command[2:2]=['--include=/policy_*/***','--exclude=*']
        with (WORK/f'{prefix}.log').open('ab',buffering=0) as log:
            worker=subprocess.Popen(command,stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
        (WORK/f'{prefix}.json').write_text(json.dumps(dict(pid=worker.pid,command=command,started=time.time()),indent=2))
        print(json.dumps(dict(pid=worker.pid,log=str(WORK/f'{prefix}.log'))))
    elif a.action=='receipts':
        assert (WORK/'recovery_verified.json').exists(),'Recovery has not verified yet'
        archive=WORK/'verified_migration_receipts.tar.gz'
        with tarfile.open(archive,'w:gz') as tar:
            for path in sorted(WORK.glob('*.json')):tar.add(path,arcname=path.name)
            tar.add(WORK/'pipeline.log',arcname='pipeline.log')
        with archive.open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
        print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size,sha256=digest)))
    elif a.action=='verify-history':
        rows=json.loads((WORK/'source_history_inventory.json').read_text());cache={}
        for row in rows:
            path=BASE/TAG/row['path'];s=path.stat();identity=(s.st_dev,s.st_ino)
            assert s.st_size==row['bytes'],row['path']
            if identity not in cache:
                with path.open('rb') as f:cache[identity]=hashlib.file_digest(f,'sha256').hexdigest()
            assert cache[identity]==row['sha256'],row['path']
        result=dict(files=len(rows),bytes=sum(r['bytes'] for r in rows),sha256_verified=True)
        (WORK/'historical_verified.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
    else:
        folder=BASE/TAG;pointer=json.loads((folder/'restart/LATEST.json').read_text())
        generation=folder/'restart'/pointer['generation']
        def digest(path):
            with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
        assert digest(generation/'manifest.json')==pointer['manifest_sha256']
        meta=json.loads((generation/'manifest.json').read_text())
        assert digest(generation/'solver.pt')==meta['solver_sha256']
        assert (generation/'frames.bin').stat().st_size==meta['frames_bytes']
        trace=json.loads((folder/'trace.json').read_text())
        assert len(trace['records'])==2676 and meta['iteration']==2580
        assert meta['trace_manifest']['records']==trace['records'][:2580]
        assert meta['policy']['average_start']==2262
        result=dict(checkpoint=2580,trace_updates=2676,replay_updates=96,
                    average_start=2262,frames_bytes=meta['frames_bytes'],manifest_verified=True,
                    solver_verified=True,full_frames_verification_pending=True)
        (WORK/'transfer_metadata_verified.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result))

if __name__=='__main__':main()
