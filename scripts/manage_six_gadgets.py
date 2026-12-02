"""Own the requested three follow-up matches, compact backup, then retained stop."""
import argparse,hashlib,json,os,re,subprocess,sys,tarfile,time
from pathlib import Path
import paramiko
from scripts.manage_six_g0 import ROOT,SOURCES,cli,rental,connect,command,read,status,stop as retained_stop

BASE=ROOT/'artifacts/pbs_six_gadgets_20261202'
REMOTE='/root/liars_poker/artifacts/pbs_six_gadgets_20261202'
DUEL='/root/liars_poker/artifacts/pbs_six_duel_20261201'
PANELS={63261329:['G50','G100'],63415361:['G50','G100']}

def stop(instance,folder):
    hold=ROOT/'artifacts/six_retirement_plan_20261201/storage_20261202'/f'hold_{instance}.json'
    if hold.exists():
        status(folder,'complete_backed_up_archive_transfer_pending',instance=instance)
        return
    retained_stop(instance,folder)

def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(path)

def optional(c,path):
    return json.loads(command(c,f'if test -f {path}; then cat {path}; else echo null; fi'))

def deploy(c,instance,folder):
    source,tag,sha=SOURCES[instance]
    inventory=command(c,'nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader')
    processes=command(c,'ps -eo pid,args')
    (folder/'process_inventory.txt').write_text(inventory+'\n'+processes)
    if instance==63261329:assert not inventory.strip(),'Unexpected GPU worker; refusing overlap'
    elif inventory.strip():
        assert 'scripts.queue_six_duel' in processes and 'scripts.exact_six_frontier' in processes,'Unexpected current GPU work'
    assert command(c,'sha256sum '+source+'/manifest.json').split()[0]==sha
    # These exact historical assets were already uploaded for G0 on both VMs.
    assets=read(c,'/root/liars_poker/artifacts/pbs_six_g0_20261201/assets_verified.json')
    assert assets['files']==9
    command(c,f'mkdir -p {REMOTE}/runtime')
    with c.open_sftp() as s:
        for name in ('runtime.tar.gz','runtime_manifest.json'):s.put(str(BASE/name),REMOTE+'/'+name)
    receipt=json.loads((BASE/'runtime_manifest.json').read_text())
    assert command(c,'sha256sum '+REMOTE+'/runtime.tar.gz').split()[0]==receipt['sha256']
    command(c,f'tar -xzf {REMOTE}/runtime.tar.gz -C {REMOTE}/runtime')
    command(c,f'ln -sfn /root/liars_poker/artifacts {REMOTE}/runtime/artifacts')
    args=f'--source {source} --tag {tag} --panels '+ ' '.join(PANELS[instance])
    if instance==63415361:args+=' --wait-dir '+DUEL
    launch=json.loads(command(c,f'cd {REMOTE}/runtime && PBS_SIX_FRONTIER_OUT={REMOTE} LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu /venv/main/bin/python -m scripts.launch_six_gadgets {args}'))
    save(folder/'launch.json',launch)
    save(folder/'deployed.json',dict(runtime_sha256=receipt['sha256'],source=source,source_sha256=sha,panels=PANELS[instance]))
    status(folder,'evaluation_queued',instance=instance,**launch)

def backup(c,instance,folder):
    source,tag,sha=SOURCES[instance]
    assert command(c,'sha256sum '+source+'/manifest.json').split()[0]==sha
    assert not command(c,'nvidia-smi --query-compute-apps=pid --format=csv,noheader').strip()
    for panel in PANELS[instance]:
        assert read(c,REMOTE+f'/{panel}_validation.json')['passed']
        for seat in (0,1):
            row=read(c,REMOTE+f'/exact/{tag}/{panel}/p{seat}/score.json')
            assert row['policy']==tag and row['n']==128
    receipt=json.loads(command(c,f'cd {REMOTE}/runtime && PBS_SIX_FRONTIER_OUT={REMOTE} /venv/main/bin/python -m scripts.pack_six_closeout'))
    assert receipt['bytes']<100*2**20
    reports=folder/'reports';reports.mkdir(exist_ok=True);archive=reports/'reports.tar.gz'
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
    for panel in PANELS[instance]:
        for seat in (0,1):
            for i in range(128):
                row=json.loads((reports/f'exact/{tag}/{panel}/p{seat}/records/{i:06d}.json').read_text())
                assert (row['left'],row['right'],row['seat'],row['index'])==(tag,panel,seat,i)
    save(folder/'backup_verified.json',dict(instance=instance,records=256*len(PANELS[instance]),receipt=receipt))

def preview(c,instance,folder):
    tag=SOURCES[instance][1];panels=[]
    for panel in PANELS[instance]:
        scores=[optional(c,REMOTE+f'/exact/{tag}/{panel}/p{s}/score.json') for s in (0,1)]
        panels.append(dict(panel=panel,scores=scores,target=128))
    save(folder/'score_preview.json',dict(tag=tag,panels=panels,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    if instance==63415361:
        from scripts.manage_six_duel import BASE as DB
        q=read(c,DUEL+'/queue.json')
        scores=[optional(c,DUEL+f'/exact/duel/source2580/p{s}/score.json') for s in (0,1)]
        save(DB/'score_preview.json',dict(scores=scores,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
        status(DB,'complete' if q.get('stage')=='all_evaluations_complete' else 'evaluating',instance=instance,
               queue=q.get('stage'),counts=[s.get('n',0) if s else 0 for s in scores])

def main(instance):
    import msvcrt
    folder=BASE/str(instance);folder.mkdir(parents=True,exist_ok=True)
    with (folder/'manager.lock').open('a+b') as lock:
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        if (folder/'backup_verified.json').exists():stop(instance,folder);return
        deadline=time.monotonic()+1800;last_start=0
        while True:
            row=rental(instance)
            if row['actual_status']=='running':break
            if time.monotonic()-last_start>300:
                cli('start','instance',instance);last_start=time.monotonic()
            status(folder,'waiting_for_retained_gpu',instance=instance,actual=row['actual_status'])
            if time.monotonic()>deadline:
                cli('stop','instance',instance);raise TimeoutError('Retained GPU unavailable after30minutes; disk retained')
            time.sleep(20)
        last_publish=0
        while True:
            try:
                with connect(rental(instance)) as c:
                    if not (folder/'deployed.json').exists():deploy(c,instance,folder)
                    q=read(c,REMOTE+'/queue.json')
                    preview(c,instance,folder)
                    status(folder,'evaluating',instance=instance,queue=q.get('stage'),panels=PANELS[instance])
                    if q.get('stage')=='failed':raise RuntimeError(str(q))
                    if time.monotonic()-last_publish>120:
                        with (folder/'publish.log').open('ab') as log:
                            subprocess.run([sys.executable,'-m','scripts.refresh_six_matrix'],cwd=ROOT,stdout=log,stderr=log,timeout=90)
                        last_publish=time.monotonic()
                    ready=q.get('stage')=='all_evaluations_complete'
                    if ready:
                        tag=SOURCES[instance][1]
                        ready=all((optional(c,REMOTE+f'/exact/{tag}/{panel}/p{seat}/score.json') or {}).get('n',0)>=128
                                  for panel in PANELS[instance] for seat in (0,1))
                    if ready:
                        if instance==63415361:
                            from scripts.manage_six_duel import backup as duel_backup,BASE as DB
                            if not (DB/'backup_verified.json').exists():duel_backup(c)
                        backup(c,instance,folder)
                        stop(instance,folder);return
            except (OSError,paramiko.SSHException,subprocess.TimeoutExpired,subprocess.CalledProcessError) as e:
                status(folder,'connection_retry',error=re.sub(r'https?://\S+','[URL omitted]',str(e)))
            time.sleep(30)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--instance',type=int,choices=list(PANELS),required=True);p.add_argument('--launch',action='store_true');a=p.parse_args()
    folder=BASE/str(a.instance);folder.mkdir(parents=True,exist_ok=True)
    if a.launch:
        env={};seen=set()
        for k,v in os.environ.items():
            if k.upper() not in seen:env[k]=v;seen.add(k.upper())
        with (folder/'manager.log').open('ab',buffering=0) as log:
            child=subprocess.Popen([sys.executable,'-u','-m','scripts.manage_six_gadgets','--instance',str(a.instance)],cwd=ROOT,env=env,
                stdin=subprocess.DEVNULL,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
        print(json.dumps(dict(instance=a.instance,pid=child.pid)))
    else:
        try:main(a.instance)
        except Exception:
            import traceback
            status(folder,'failed',error=re.sub(r'https?://\S+','[URL omitted]',traceback.format_exc()));raise
