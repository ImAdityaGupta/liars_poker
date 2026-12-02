"""Finish user-authorized archival and STOP ONLY the three named 5090s.

Every stop is gated on local archive checks, full storage
round-trip hashes, relocated resume/save/reload and policy-query validation.
All source disks are retained. User revoked destruction on 2 December morning.
"""
import argparse,hashlib,json,os,shlex,subprocess,sys,time,traceback
import paramiko
from pathlib import Path
from scripts.manage_six_g0 import ROOT,cli,rental,connect,command
from scripts.manage_old_research_transfer import client
from vastai.api.storage import copy
BASE=ROOT/'artifacts/six_retirement_plan_20261201/storage_20261202'
REMOTE='/root/liars_poker/artifacts/s6_storage_20261202'
OLD='/root/liars_poker/artifacts/old_research_selected_20261202'
IDS=(61054688,63261329,63415361)

def write(name,value):
    p=BASE/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(value,indent=2));t.replace(p)
def status(stage,**kw):
    value=dict(stage=stage,utc=time.time(),**kw);write('retirement_status.json',value);print(json.dumps(value),flush=True)
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def remote_json(s,path):
    try:
        with s.open(path) as f:return json.load(f)
    except FileNotFoundError:return None
def put_script(s,name,folder):s.put(str(ROOT/'scripts'/name),folder+'/'+name)

def old_policy_check(c,s):
    result=remote_json(s,OLD+'/policies_verified.json')
    if result:
        assert result['passed'];write('old_policies_verified.json',result);return True
    state=remote_json(s,OLD+'/status.json') or {}
    if state.get('stage')!='ready_for_download':return False
    if not (BASE/'old_policy_check_launched.json').exists():
        runtime=REMOTE+'/relocation_smoke/runtime'
        put_script(s,'check_old_research_preservation.py',runtime+'/scripts')
        cmd='cd '+runtime+' && /venv/main/bin/python -u -m scripts.check_old_research_preservation '+OLD+'/files'
        pid=command(c,'nohup bash -c '+shlex.quote(cmd)+' > '+OLD+'/policy_check.log 2>&1 < /dev/null & echo $!').strip()
        write('old_policy_check_launched.json',dict(pid=pid,utc=time.time()))
    return False

def restored_policy_check(c,s):
    result=remote_json(s,REMOTE+'/restored_policies_verified.json')
    if result:
        assert result['passed'] and '/restore/' in result['policies'][0]['path']
        write('restored_policies_verified.json',result);return True
    if not (BASE/'restored_policy_check_launched.json').exists():
        runtime=REMOTE+'/relocation_smoke/runtime'
        # This script reads the full round-trip copy, not the source hardlinks.
        cmd='cd '+runtime+' && /venv/main/bin/python -u -m scripts.check_s6_archive_playability '+REMOTE+'/restore '+REMOTE+'/relocation_smoke && cp '+REMOTE+'/relocation_smoke/policy_verified.json '+REMOTE+'/restored_policies_verified.json'
        pid=command(c,'nohup bash -c '+shlex.quote(cmd)+' > '+REMOTE+'/restored_policy_check.log 2>&1 < /dev/null & echo $!').strip()
        write('restored_policy_check_launched.json',dict(pid=pid,utc=time.time()))
    return False

def support(c,s):
    directory=BASE/'support';directory.mkdir(exist_ok=True)
    import shutil
    for name in ('restore_s6_archive.py','verify_s6_archive_files.py','check_s6_archive_playability.py','reload_s6_archive_checkpoint.py'):
        shutil.copy2(ROOT/'scripts'/name,directory/name)
    shutil.copy2(ROOT/'docs/explainers/six_ply_archive_restore.md',directory/'RESTORE.md')
    shutil.copy2(BASE/'packages.txt',directory/'packages.txt')
    for name in ('resume_passed.json','policy_verified.json','reload_verified.json','local_preservation_verified.json','restored_policies_verified.json','old_policies_verified.json','restore_verified.json'):
        shutil.copy2(BASE/name,directory/name)
    shutil.copy2(ROOT/'artifacts/old_research_backup_20261202/verified.json',directory/'old_research_laptop_verified.json')
    spec=[dict(path=p.name,bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(directory.iterdir()) if p.is_file() and p.name!='SUPPORT_MANIFEST.json']
    (directory/'SUPPORT_MANIFEST.json').write_text(json.dumps(dict(files=spec),indent=2))
    command(c,'mkdir -p '+REMOTE+'/support '+REMOTE+'/support_return')
    for p in directory.iterdir():s.put(str(p),REMOTE+'/support/'+p.name)
    # Main payload is already fully restored and hashed before these writes.
    if not (BASE/'support_uploaded.json').exists():
        result=copy(client(),'C.63415361','V.63635990',REMOTE+'/support/','/showdown_s6/support/')
        if isinstance(result,str):result=json.loads(result)
        assert result.get('success');write('support_uploaded.json',dict(utc=time.time()))
    deadline=time.monotonic()+1800;last=0
    while time.monotonic()<deadline:
        if time.monotonic()-last>120:
            result=copy(client(),'V.63635990','C.63415361','/showdown_s6/support/',REMOTE+'/support_return/')
            if isinstance(result,str):result=json.loads(result)
            assert result.get('success');last=time.monotonic()
        good=True
        for r in spec:
            try:
                with s.open(REMOTE+'/support_return/'+r['path'],'rb') as f:
                    b=f.read();good &= len(b)==r['bytes'] and hashlib.sha256(b).hexdigest()==r['sha256']
            except FileNotFoundError:good=False
        if good:
            write('support_roundtrip_verified.json',dict(passed=True,files=spec,utc=time.time()));return
        time.sleep(20)
    raise TimeoutError('Support read-back incomplete; sources retained')

def retire():
    # Re-read every required receipt immediately before a lifecycle operation.
    gates=['local_preservation_verified','resume_passed','reload_verified','old_policies_verified','restored_policies_verified','support_roundtrip_verified']
    for name in gates:assert json.loads((BASE/(name+'.json')).read_text())['passed'],name
    restored=json.loads((BASE/'restore_verified.json').read_text());manifest=json.loads((BASE/'MANIFEST.json').read_text())
    assert restored['stage']=='all_restored_files_hash_verified' and restored['bytes']==manifest['bytes']==240914042237
    assert restored['files']==len(manifest['files'])==1702
    old=ROOT/'artifacts/old_research_backup_20261202';receipt=json.loads((old/'verified.json').read_text())
    assert receipt['stage']=='archive_verified' and receipt['files']==46583 and not receipt['historical_hash_mismatches']
    assert (old/'old_research_selected.tar.zst').stat().st_size==receipt['bytes']
    assert sha(old/'old_research_selected.tar.zst')==receipt['sha256']
    volumes=json.loads(cli('show','volumes','--raw'));assert any(v['id']==63635990 for v in volumes)
    certificate=dict(authorized_action='stop_retain_disks_only',authorized_instances=list(IDS),volume=63635990,volume_path='/showdown_s6/',
        primary_manifest_sha256=sha(BASE/'MANIFEST.json'),old_laptop_archive_sha256=receipt['sha256'],
        gates={n:sha(BASE/(n+'.json')) for n in gates},utc=time.time())
    write('retirement_certificate.json',certificate)
    for i in IDS:
        rows=json.loads(cli('show','instances','--raw'));row=next((r for r in rows if r['id']==i),None)
        if row is None:
            raise RuntimeError('Source instance unexpectedly absent; destruction is not authorized')
        assert '5090' in row.get('gpu_name','')
        status('stopping_verified_source_retaining_disk',instance=i)
        if row.get('actual_status')!='exited':
            result=cli('stop','instance',i);write(f'stop_{i}.json',dict(instance=i,response=result,utc=time.time()))
    deadline=time.monotonic()+600
    while True:
        remaining=json.loads(cli('show','instances','--raw'));owned={r['id']:r for r in remaining if r['id'] in IDS}
        assert set(owned)==set(IDS),'A source disk unexpectedly disappeared'
        if all(r.get('actual_status')=='exited' for r in owned.values()):break
        if time.monotonic()>deadline:raise TimeoutError('Stop requests submitted; waiting for provider confirmation')
        time.sleep(15)
    assert any(v['id']==63635990 for v in json.loads(cli('show','volumes','--raw')))
    status('all_three_5090s_stopped_disks_retained',instances=list(IDS),volume=63635990,storage_usd_per_30days=9.333333333333334)
    note='\n\n## Archival completed; sources stopped, disks retained\n\nAll three authorized 5090 rentals (61054688,63261329,63415361) were stopped after the preservation gates passed. NONE was destroyed. S6 also remains on volume63635990; selected research and evaluation records are on the laptop. The machine-readable certificate is `artifacts/six_retirement_plan_20261201/storage_20261202/retirement_certificate.json`. The user will review before any destruction. No other rentals were changed.\n'
    with (ROOT/'docs/experiments/showdown_rank6/2026-12-02_05-30-00_archive_execution.md').open('a',encoding='utf8') as f:f.write(note)
    p=ROOT/'REMOTE_EXPERIMENTS.md';oldtext=p.read_text(encoding='utf8');p.write_text('# Running experiments on rented machines\n\n**2 December: all three S6/research 5090s STOPPED after verified archival; disks RETAINED. Do not destroy without new permission.**\nRetained volume63635990 stores resumable/playable4685 and playable2580.\nSelected research and final evaluation records are on the laptop.\nSee `docs/explainers/six_ply_archive_restore.md` and the retirement certificate.\nNo A4000 or unrelated rental was changed. Historical notes below describe former state.\n\n'+oldtext.split('\n',1)[1],encoding='utf8')

def main():
    deadline=time.monotonic()+24*3600
    while time.monotonic()<deadline:
        try:
            with connect(rental(63415361)) as c,c.open_sftp() as s:
                c.get_transport().set_keepalive(30)
                old_ok=old_policy_check(c,s)
                full=remote_json(s,REMOTE+'/restore_verified.json')
                restore_ok=False
                if full:
                    assert full['stage']=='all_restored_files_hash_verified' and full['bytes']==240914042237
                    write('restore_verified.json',full);restore_ok=restored_policy_check(c,s)
                local_old=ROOT/'artifacts/old_research_backup_20261202/verified.json'
                if old_ok and restore_ok and local_old.exists():
                    status('verifying_restore_instructions_on_storage');support(c,s);break
                status('awaiting_verified_transfers',old_policy_check=old_ok,old_laptop_backup=local_old.exists(),volume_hashes=bool(full),restored_policy_check=restore_ok)
        except (OSError,EOFError,paramiko.SSHException,subprocess.TimeoutExpired) as e:status('connection_retry',error=type(e).__name__)
        time.sleep(60)
    else:raise TimeoutError('Archival deadline exceeded; source disks retained')
    retire()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        with (BASE/'retirement_manager.log').open('ab',buffering=0) as log:
            child=subprocess.Popen([sys.executable,'-u','-m','scripts.finish_s6_retirement'],cwd=ROOT,stdout=log,stderr=log,stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
        print(json.dumps(dict(pid=child.pid)))
    else:
        try:main()
        except Exception:status('failed_sources_retained',error=traceback.format_exc());raise
