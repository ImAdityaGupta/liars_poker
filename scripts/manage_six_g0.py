"""Deploy the two requested G0 matches, verify backups, stop retained rentals.

No training, checkpoint migration, destruction or new rental. 63261329 already
has a queued start request; wait for it rather than renting another GPU.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile
import time
import paramiko

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'artifacts/pbs_six_g0_20261201'
REMOTE='/root/liars_poker/artifacts/pbs_six_g0_20261201'
CORE='/root/liars_poker/artifacts/pbs_six_closeout_20261201'
CLI=str(ROOT/'.venv/Scripts/vastai.exe')
SOURCES={
    63415361:(CORE+'/source_checkpoint','six4685','50bb0e49abe56352ba9f8de734e0f5380d94fd6a7ff2f3ea7cb4a025f5bdebb1'),
    63261329:('/root/liars_poker/artifacts/pbs_uniform_six_20261129/production_uniform6_fixed10m_20261130/restart/update_00002580_1796081460544674539',
              'six2580','714a10b426f3b4c2f471b23544aff987d48be1f54351d65aab62b23efbb02f01')}


def cli(*args):
    return subprocess.run([CLI,*map(str,args)],capture_output=True,text=True,check=True,timeout=60).stdout


def rental(instance):
    return next(r for r in json.loads(cli('show','instances','--raw')) if r['id']==instance)


def endpoint(row):
    ports=row.get('ports') or {}
    if isinstance(ports,str):ports=json.loads(ports)
    direct=ports.get('22/tcp',[])
    return (row['public_ipaddr'],int(direct[0]['HostPort'])) if direct else (row['ssh_host'],int(row['ssh_port']))


def connect(row):
    host,port=endpoint(row)
    c=paramiko.SSHClient();c.load_system_host_keys();c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    c.connect(host,port=port,username='root',key_filename=str(Path.home()/'.ssh/arena_key'),
              look_for_keys=False,allow_agent=False,timeout=20,banner_timeout=25)
    return c


def command(c,line,timeout=240):
    _,out,err=c.exec_command(line,timeout=timeout);data=out.read().decode();error=err.read().decode()
    code=out.channel.recv_exit_status()
    if code:raise RuntimeError(f'Remote exit {code}: {line}\n{error[-1500:]}')
    return data


def read(c,path):return json.loads(command(c,'cat '+shlex.quote(path)))


def status(folder,stage,**kw):
    row=dict(stage=stage,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
    temp=folder/'status.tmp';temp.write_text(json.dumps(row,indent=2));temp.replace(folder/'status.json')
    print(json.dumps(row),flush=True)


def deploy(c,instance,folder):
    source,tag,sha=SOURCES[instance]
    # An idle VM is expected: pgrep exits 1 when no Python jobs exist.
    # Keep GPU errors fatal and use ps, whose success does not require a match.
    inventory=command(c,'nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader')
    inventory+='\n'+command(c,'ps -eo pid,args')
    (folder/'process_inventory.txt').write_text(inventory)
    if instance==63261329:
        assert not command(c,'nvidia-smi --query-compute-apps=pid --format=csv,noheader').strip(),'Old GPU unexpectedly busy'
    assert command(c,'sha256sum '+source+'/manifest.json').split()[0]==sha
    command(c,'mkdir -p '+REMOTE+'/runtime')
    with c.open_sftp() as s:
        for name in ('runtime.tar.gz','runtime_manifest.json'):
            s.put(str(BASE/name),REMOTE+'/'+name)
    receipt=json.loads((BASE/'runtime_manifest.json').read_text())
    assert command(c,'sha256sum '+REMOTE+'/runtime.tar.gz').split()[0]==receipt['sha256']
    command(c,f'tar -xzf {REMOTE}/runtime.tar.gz -C {REMOTE}/runtime; ln -sfn /root/liars_poker/artifacts {REMOTE}/runtime/artifacts')
    config=dict(instance=instance,source=source,tag=tag,manifest_sha256=sha,target=128,
                opponent='G0',matrix='original frozen 2x2 bank',average_start=2262,update=int(tag[3:]))
    (folder/'config.json').write_text(json.dumps(config,indent=2))
    with c.open_sftp() as s:s.put(str(folder/'config.json'),REMOTE+'/config.json')
    status(folder,'runtime_ready',tag=tag)


def launch(c,instance,folder):
    receipt=json.loads((folder/'upload_verified.json').read_text());assert receipt['files']==9
    with c.open_sftp() as s:s.put(str(folder/'upload_verified.json'),REMOTE+'/assets_verified.json')
    source,tag,_=SOURCES[instance]
    # Launch through a tiny checked-in helper; no shell background quoting.
    cmd=f'cd {REMOTE}/runtime && PBS_SIX_FRONTIER_OUT={REMOTE} LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu /venv/main/bin/python -m scripts.launch_six_g0 --source {source} --tag {tag}'
    if instance==63415361:cmd+=' --wait-complete '+CORE+'/complete.json'
    result=json.loads(command(c,cmd));(folder/'launch.json').write_text(json.dumps(result,indent=2))
    status(folder,'evaluation_queued',**result)


def backup(c,instance,folder):
    source,tag,sha=SOURCES[instance]
    assert command(c,'sha256sum '+source+'/manifest.json').split()[0]==sha
    assert read(c,REMOTE+'/g0_validation.json')['passed']
    for seat in (0,1):
        row=read(c,f'{REMOTE}/exact/{tag}/G0/p{seat}/score.json')
        assert row['policy']==tag and row['n']==128
    assert not command(c,'nvidia-smi --query-compute-apps=pid --format=csv,noheader').strip()
    raw=command(c,f'cd {REMOTE}/runtime && PBS_SIX_FRONTIER_OUT={REMOTE} /venv/main/bin/python -m scripts.pack_six_closeout')
    receipt=json.loads(raw);assert receipt['bytes']<100*2**20
    reports=folder/'reports';reports.mkdir(exist_ok=True);archive=reports/'reports.tar.gz'
    with c.open_sftp() as s:s.get(REMOTE+'/reports.tar.gz',str(archive))
    with archive.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==receipt['sha256']
    with tarfile.open(archive) as tar:
        for member in tar:
            dest=(reports/member.name).resolve();assert member.isfile() and dest.is_relative_to(reports.resolve())
            dest.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(member) as src,dest.open('wb') as dst:
                while block:=src.read(1024*1024):dst.write(block)
    for spec in receipt['files']:
        path=reports/spec['path'];assert path.stat().st_size==spec['bytes']
        with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==spec['sha256']
    for seat in (0,1):
        for i in range(128):
            row=json.loads((reports/f'exact/{tag}/G0/p{seat}/records/{i:06d}.json').read_text())
            assert row['left']==tag and row['right']=='G0' and row['seat']==seat and row['index']==i
    (folder/'backup_verified.json').write_text(json.dumps(dict(instance=instance,tag=tag,records=256,receipt=receipt),indent=2))
    status(folder,'backup_verified',records=256)


def stop(instance,folder):
    cli('stop','instance',instance)
    for _ in range(30):
        row=rental(instance)
        if row['actual_status'] in ('exited','stopped') and row['intended_status']=='stopped':
            status(folder,'complete_stopped_disk_retained',instance=instance);return
        time.sleep(5)
    raise RuntimeError('Stop requested, confirmation pending')


def main(instance):
    import msvcrt
    folder=BASE/str(instance);folder.mkdir(parents=True,exist_ok=True)
    with (folder/'manager.lock').open('a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        deadline=time.monotonic()+12*3600
        last_start=0
        while True:
            row=rental(instance)
            if row['actual_status']=='running':break
            if instance==63261329 and row['intended_status']=='stopped' and time.monotonic()-last_start>=300:
                reply=cli('start','instance',instance)
                (folder/'last_start_reply.txt').write_text(reply);last_start=time.monotonic()
            status(folder,'waiting_for_retained_gpu',instance=instance,actual=row['actual_status'],intended=row['intended_status'])
            if time.monotonic()>deadline:
                cli('stop','instance',instance);raise TimeoutError('No GPU available within 12h; queued start cancelled, disk retained')
            time.sleep(60)
        host,port=endpoint(row);(folder/'endpoint.json').write_text(json.dumps(dict(host=host,port=port)))
        with connect(row) as c:deploy(c,instance,folder)
        upload=None
        if instance==63261329 and not (folder/'upload_verified.json').exists():
            env=dict(os.environ,PBS_SIX_FRONTIER_OUT=str(folder),PBS_SIX_UPLOAD_HOST=host,PBS_SIX_UPLOAD_PORT=str(port))
            with (folder/'upload.log').open('ab') as log:
                upload=subprocess.Popen([sys.executable,'-u','-m','scripts.upload_six_frontier_assets'],cwd=ROOT,env=env,
                    stdin=subprocess.DEVNULL,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
        while not (folder/'upload_verified.json').exists():
            if upload is not None and upload.poll() is not None:raise RuntimeError('Asset upload failed; inspect upload.log')
            if time.monotonic()>deadline:raise TimeoutError('G0 asset upload deadline')
            status(folder,'uploading_verified_G0_assets',instance=instance);time.sleep(30)
        with connect(row) as c:launch(c,instance,folder)
        while time.monotonic()<deadline:
            try:
                with connect(row) as c:
                    q=read(c,REMOTE+'/queue.json')
                    if q.get('stage')=='failed':raise RuntimeError(str(q))
                    status(folder,'evaluating',instance=instance,queue=q.get('stage'))
                    _,tag,_=SOURCES[instance];scores=[]
                    for seat in (0,1):
                        path=f'{REMOTE}/exact/{tag}/G0/p{seat}/score.json'
                        present=command(c,f'if test -f {path}; then cat {path}; else echo null; fi')
                        scores.append(json.loads(present))
                    temp=folder/'score_preview.tmp'
                    temp.write_text(json.dumps(dict(tag=tag,instance=instance,scores=scores,
                        utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())),indent=2))
                    temp.replace(folder/'score_preview.json')
                    if q.get('stage')=='all_evaluations_complete':
                        backup(c,instance,folder)
                        if instance==63415361:
                            from scripts.finish_six_closeout import finish
                            assert read(c,CORE+'/queue.json')['stage']=='all_evaluations_complete'
                            finish(c)
                            status(folder,'complete_stopped_disk_retained',instance=instance)
                        else:stop(instance,folder)
                        return
            except (OSError,paramiko.SSHException) as error:
                status(folder,'connection_retry',error=str(error))
            time.sleep(30)
        raise TimeoutError('G0 evaluation deadline; progress retained')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--instance',type=int,choices=list(SOURCES),required=True);a=p.parse_args()
    try:main(a.instance)
    except Exception:
        import traceback
        status(BASE/str(a.instance),'failed',error=traceback.format_exc());raise
