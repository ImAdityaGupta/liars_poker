"""Transfer only the saved2580 average, score on63415361, back up and stop.

Original checkpoints and training runtimes are read-only. No rental destruction.
Restartable stages and per-game records preserve work after interruption.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time
import paramiko
from scripts.manage_six_g0 import ROOT, cli, rental, connect, command, read, status, stop

OLD=63261329
NEW=63415361
BASE=ROOT/'artifacts/pbs_six_duel_20261201'
REMOTE='/root/liars_poker/artifacts/pbs_six_duel_20261201'
SOURCE='/root/liars_poker/artifacts/pbs_six_closeout_20261201/source_checkpoint'
ENV=f'PBS_SIX_FRONTIER_OUT={REMOTE} PBS_SIX_FRONTIER_SOURCE={REMOTE}/source2580 LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu'


def save(name,obj):
    p=BASE/name;q=p.with_suffix('.tmp');q.write_text(json.dumps(obj,indent=2));q.replace(p)


def setup():
    if not (BASE/'export_verified.json').exists():
        with connect(rental(OLD)) as c:
            receipt=read(c,REMOTE+'/source2580/export_verified.json')
            assert receipt['passed'] and receipt['metrics']['updates']==2580
            save('export_verified.json',receipt)
            from scripts.manage_six_g0 import backup, BASE as G0BASE
            assert read(c,'/root/liars_poker/artifacts/pbs_six_g0_20261201/queue.json')['stage']=='all_evaluations_complete'
            if not (G0BASE/str(OLD)/'backup_verified.json').exists():backup(c,OLD,G0BASE/str(OLD))
    row=rental(NEW)
    if row['actual_status']!='running':
        cli('start','instance',NEW)
        status(BASE,'starting_retained_evaluator',instance=NEW)
        deadline=time.monotonic()+600
        while time.monotonic()<deadline:
            time.sleep(10);row=rental(NEW)
            if row['actual_status']=='running':break
        else:
            cli('stop','instance',NEW)
            raise RuntimeError('Retained evaluator unavailable after10minutes; start cancelled, data retained')
    for attempt in range(30):
        try:
            c=connect(row);break
        except (OSError,paramiko.SSHException):time.sleep(5)
    else:raise RuntimeError('Evaluator SSH did not become ready')
    with c:
        expected_runtime=json.loads((BASE/'runtime_manifest.json').read_text())['sha256']
        deployed=json.loads((BASE/'deployed.json').read_text()) if (BASE/'deployed.json').exists() else {}
        if deployed.get('runtime_sha256')!=expected_runtime:
            inventory=command(c,'nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader')
            assert not inventory.strip(),'Unexpected GPU worker; do not overlap'
            (BASE/'process_inventory.txt').write_text(command(c,'ps -eo pid,args'))
            assert command(c,'sha256sum '+SOURCE+'/manifest.json').split()[0]=='50bb0e49abe56352ba9f8de734e0f5380d94fd6a7ff2f3ea7cb4a025f5bdebb1'
            command(c,f'mkdir -p {REMOTE}/runtime {REMOTE}/source2580')
            with c.open_sftp() as s:
                for name in ('runtime.tar.gz','runtime_manifest.json'):
                    s.put(str(BASE/name),REMOTE+'/'+name)
            receipt=json.loads((BASE/'runtime_manifest.json').read_text())
            assert command(c,'sha256sum '+REMOTE+'/runtime.tar.gz').split()[0]==receipt['sha256']
            command(c,f'tar -xzf {REMOTE}/runtime.tar.gz -C {REMOTE}/runtime')
            command(c,f'ln -sfn /root/liars_poker/artifacts {REMOTE}/runtime/artifacts')
            save('deployed.json',dict(instance=NEW,runtime_sha256=receipt['sha256']))
    if not (BASE/'copy_requested.json').exists():
        from vastai.api.client import VastClient
        from vastai.api.storage import copy
        key=(Path.home()/'.config/vastai/vast_api_key').read_text().strip()
        client=VastClient(api_key=key,timeout=60,retry=1)
        result=copy(client,f'C.{OLD}',f'C.{NEW}',REMOTE+'/source2580/',REMOTE+'/source2580/')
        while isinstance(result,str):
            try:result=json.loads(result)
            except json.JSONDecodeError:break
        if not isinstance(result,dict) or result.get('success') is False:
            raise RuntimeError('Vast transfer request failed; no credentials or signed links logged')
        # Signed transport URLs are deliberately not retained in logs.
        save('copy_requested.json',dict(success=True,source=OLD,destination=NEW,
            total_bytes=json.loads((BASE/'export_verified.json').read_text())['total_bytes'],
            response_keys=sorted(result),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        status(BASE,'transferring_saved_average',instance=NEW,total_gib=42.15)


def transferred(c):
    receipt=json.loads((BASE/'export_verified.json').read_text())
    ready=True;count=0
    with c.open_sftp() as s:
        for spec in receipt['files']:
            try:n=s.stat(REMOTE+'/source2580/'+spec['path']).st_size
            except FileNotFoundError:n=0
            count+=n;ready &= n==spec['bytes']
        try:ready &= json.loads(s.open(REMOTE+'/source2580/export_verified.json').read())==receipt
        except FileNotFoundError:ready=False
        verified_bytes=0
        try:
            sizes={r['path']:r['bytes'] for r in receipt['files']}
            for name in s.listdir(REMOTE+'/ranges'):
                if not name.endswith('.json'):continue
                file,offset=name[:-5].rsplit('_',1)
                if file in sizes:verified_bytes+=min(512*2**20,sizes[file]-int(offset))
        except FileNotFoundError:pass
    status(BASE,'transfer_complete' if ready else 'transferring_saved_average',bytes=max(count,verified_bytes),total_bytes=receipt['total_bytes'])
    return ready


def backup(c):
    assert read(c,REMOTE+'/duel_validation.json')['passed']
    assert not command(c,'nvidia-smi --query-compute-apps=pid --format=csv,noheader').strip()
    for seat in (0,1):
        score=read(c,f'{REMOTE}/exact/duel/source2580/p{seat}/score.json')
        assert score['policy']=='six4685' and score['n']==128
    receipt=json.loads(command(c,f'cd {REMOTE}/runtime && {ENV} /venv/main/bin/python -m scripts.pack_six_closeout'))
    assert receipt['bytes']<100*2**20
    reports=BASE/'reports';reports.mkdir(exist_ok=True);archive=reports/'reports.tar.gz'
    with c.open_sftp() as s:s.get(REMOTE+'/reports.tar.gz',str(archive))
    with archive.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==receipt['sha256']
    with tarfile.open(archive) as tar:
        for member in tar:
            dest=(reports/member.name).resolve();assert member.isfile() and dest.is_relative_to(reports.resolve())
            dest.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(member) as src,dest.open('wb') as dst:
                while block:=src.read(2**20):dst.write(block)
    for spec in receipt['files']:
        path=reports/spec['path'];assert path.stat().st_size==spec['bytes']
        with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==spec['sha256']
    for seat in (0,1):
        for i in range(128):
            record=json.loads((reports/f'exact/duel/source2580/p{seat}/records/{i:06d}.json').read_text())
            assert (record['left'],record['right'],record['seat'],record['index'])==('six4685','source2580',seat,i)
    save('backup_verified.json',dict(instance=NEW,records=256,receipt=receipt))


def main():
    import msvcrt
    BASE.mkdir(parents=True,exist_ok=True)
    with (BASE/'manager.lock').open('a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        if (BASE/'backup_verified.json').exists():
            stop(NEW,BASE);return
        setup();began=time.monotonic();last_publish=0
        while True:
            try:
                row=rental(NEW)
                if row['actual_status']!='running':raise RuntimeError('Evaluator stopped unexpectedly; saved progress retained')
                with connect(row) as c:
                    if not (BASE/'launch.json').exists():
                        if not transferred(c):
                            if time.monotonic()-began>5400:raise TimeoutError('Transfer not complete after90min; inspect before retry')
                            time.sleep(30);continue
                        result=json.loads(command(c,f'cd {REMOTE}/runtime && {ENV} /venv/main/bin/python -m scripts.launch_six_duel --source {SOURCE}'))
                        save('launch.json',result)
                    q=read(c,REMOTE+'/queue.json')
                    if q.get('stage')=='failed':raise RuntimeError(str(q))
                    validation=command(c,f'if test -f {REMOTE}/duel_validation.json; then cat {REMOTE}/duel_validation.json; else echo null; fi')
                    if json.loads(validation) and not (BASE/'old_stopped.json').exists():
                        assert json.loads(validation)['passed']
                        save('duel_validation.json',json.loads(validation))
                        from scripts.manage_six_g0 import BASE as G0BASE
                        assert (G0BASE/str(OLD)/'backup_verified.json').exists()
                        stop(OLD,G0BASE/str(OLD));save('old_stopped.json',dict(instance=OLD,disk_retained=True))
                    scores=[]
                    for seat in (0,1):
                        path=f'{REMOTE}/exact/duel/source2580/p{seat}/score.json'
                        scores.append(json.loads(command(c,f'if test -f {path}; then cat {path}; else echo null; fi')))
                    save('score_preview.json',dict(scores=scores,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
                    status(BASE,'evaluating',instance=NEW,queue=q.get('stage'),counts=[s.get('n',0) if s else 0 for s in scores])
                    if time.monotonic()-last_publish>120:
                        with (BASE/'publish.log').open('ab') as log:
                            subprocess.run([sys.executable,'-m','scripts.refresh_six_matrix'],cwd=ROOT,stdout=log,stderr=log,timeout=90)
                        last_publish=time.monotonic()
                    if q.get('stage')=='all_evaluations_complete':
                        backup(c)
                        stop(NEW,BASE);return
            except (OSError,paramiko.SSHException,subprocess.TimeoutExpired,subprocess.CalledProcessError) as error:
                status(BASE,'connection_retry',error=re.sub(r'https?://\S+','[URL omitted]',str(error)))
            time.sleep(30)


if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        status(BASE,'failed',error=re.sub(r'https?://\S+','[URL omitted]',traceback.format_exc()))
        raise
