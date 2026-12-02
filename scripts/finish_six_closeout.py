"""Laptop guard: verify all four panels/backups, then stop 63415361, retain disk.

Explicitly authorized 1 December 2026. Never destroys or resumes any rental.
The large immutable checkpoint remains on the stopped machine.
"""
import hashlib
import json
import shlex
import subprocess
import tarfile
import time
from pathlib import Path
import paramiko

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/pbs_six_closeout_20261201'
DEST='/root/liars_poker/artifacts/pbs_six_closeout_20261201'
RUNTIME=DEST+'/runtime'
INSTANCE=63415361


def status(stage,**kw):
    row=dict(stage=stage,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
    p=OUT/'finish_status.json';q=p.with_suffix('.tmp');q.write_text(json.dumps(row,indent=2));q.replace(p)
    print(json.dumps(row),flush=True)


def connect():
    c=paramiko.SSHClient();c.load_system_host_keys();c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect('113.150.232.222',port=42208,username='root',key_filename=str(Path.home()/'.ssh/arena_key'),
              look_for_keys=False,allow_agent=False,timeout=20)
    return c


def command(c,text,timeout=240):
    _,out,err=c.exec_command(text,timeout=timeout)
    data=out.read().decode();error=err.read().decode();code=out.channel.recv_exit_status()
    if code:raise RuntimeError(f'Remote command failed ({code}): {text}\n{error[-1500:]}')
    return data


def get_json(c,path):return json.loads(command(c,'cat '+shlex.quote(path)))


def finish(c):
    config=get_json(c,DEST+'/frozen_policy.json')
    assert config['instance']==INSTANCE
    expected=config['panels'];assert expected=={'H152':128,'2x2_50':128,'N0':128,'N2':192}
    for panel,n in expected.items():
        for seat in (0,1):
            row=get_json(c,f'{DEST}/exact/current/{panel}/p{seat}/score.json')
            assert row['n']==n and row['policy']==config['tag']
    assert command(c,f'sha256sum {config["source"]}/manifest.json').split()[0]==config['manifest_sha256']
    verified=get_json(c,DEST+'/checkpoint_verified.json');assert verified['passed']
    assert not command(c,'nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader').strip(), 'GPU still busy'
    status('backing_up_completed_results')
    raw=command(c,f'cd {RUNTIME} && PBS_SIX_FRONTIER_OUT={DEST} /venv/main/bin/python -m scripts.pack_six_closeout')
    receipt=json.loads(raw);assert receipt['bytes']<200*2**20
    reports=OUT/'reports';reports.mkdir(exist_ok=True)
    archive=reports/'reports.tar.gz'
    with c.open_sftp() as s:s.get(DEST+'/reports.tar.gz',str(archive))
    with archive.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==receipt['sha256']
    with tarfile.open(archive) as tar:
        for member in tar:
            assert member.isfile() and member.size<20*2**20
            target=(reports/member.name).resolve();assert target.is_relative_to(reports.resolve())
            target.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(member) as src,target.open('wb') as dst:
                while block:=src.read(1024*1024):dst.write(block)
    for row in receipt['files']:
        path=reports/row['path'];assert path.stat().st_size==row['bytes']
        with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==row['sha256']
    total=0
    for panel,n in expected.items():
        for seat in (0,1):
            folder=reports/f'exact/current/{panel}/p{seat}'
            assert json.loads((folder/'score.json').read_text())['n']==n
            for i in range(n):
                row=json.loads((folder/f'records/{i:06d}.json').read_text())
                assert row['index']==i and row['seat']==seat and row['right']==panel and row['left']==config['tag']
                total+=1
    result=dict(instance=INSTANCE,checkpoint=config,receipt=receipt,verified_records=total,
                note='Large immutable checkpoint and policies retained on VM disk; compact results and resume instructions verified locally')
    (OUT/'backup_verified.json').write_text(json.dumps(result,indent=2))
    status('backup_verified_stopping_gpu',records=total,instance=INSTANCE)
    assert INSTANCE==63415361
    cli=str(ROOT/'.venv/Scripts/vastai.exe')
    stopped=subprocess.run([cli,'stop','instance',str(INSTANCE)],capture_output=True,text=True,timeout=60,check=True)
    (OUT/'stop_cli.txt').write_text(stopped.stdout+stopped.stderr)
    for _ in range(24):
        raw=subprocess.run([cli,'show','instances','--raw'],capture_output=True,text=True,timeout=60,check=True)
        rows=json.loads(raw.stdout)
        selected=[{k:r.get(k) for k in ('id','actual_status','intended_status')} for r in rows if r['id'] in (INSTANCE,63261329)]
        (OUT/'stop_instances.json').write_text(json.dumps(selected,indent=2))
        row=next(r for r in selected if r['id']==INSTANCE)
        if row['actual_status'] in ('exited','stopped') and row['intended_status']=='stopped':
            status('evaluations_backed_up_gpu_stopped_disk_retained',instances=selected,records=total)
            return
        time.sleep(5)
    raise TimeoutError('Stop requested; confirmation still pending')


def main():
    import msvcrt
    with (OUT/'finish.lock').open('a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        deadline=time.time()+16*3600;notified=False;failures=0
        while time.time()<deadline:
            try:
                with connect() as c:
                    if not notified and (OUT/'upload_verified.json').exists():
                        receipt=json.loads((OUT/'upload_verified.json').read_text())
                        rows=json.loads((OUT/'asset_manifest.json').read_text());assert receipt['files']==len(rows)==17
                        with c.open_sftp() as s:
                            with s.open(DEST+'/opponents_verified.json.tmp','w') as f:f.write(json.dumps(receipt))
                            s.rename(DEST+'/opponents_verified.json.tmp',DEST+'/opponents_verified.json')
                        notified=True
                    queue=get_json(c,DEST+'/queue.json');failures=0
                    if queue['stage']=='failed':raise ValueError('Evaluation queue failed; protected checkpoint retained: '+str(queue))
                    if queue['stage']=='all_evaluations_complete':finish(c);return
                    status('waiting_for_evaluations',queue=queue['stage'],opponents_verified=notified)
            except (OSError,paramiko.SSHException) as e:
                failures+=1;status('connection_retry',consecutive_failures=failures,error=str(e))
                if failures>=20:raise
            time.sleep(30)
        raise TimeoutError('Observer deadline reached; no stop performed')


if __name__=='__main__':
    try:main()
    except Exception:
        import traceback
        status('completion_guard_failed',error=traceback.format_exc());raise
