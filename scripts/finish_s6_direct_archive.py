"""Complete direct archive checks and STOP sources/helper. Never destroys anything."""
import hashlib,json,shlex,shutil,subprocess,sys,time,traceback
from pathlib import Path
import paramiko
from scripts.manage_six_g0 import ROOT,cli,rental,connect,command
from scripts.finish_s6_retirement import BASE,old_policy_check,remote_json,status,sha,write
HELPER=63649537;VOLUME=63649536;DEST='/archive/showdown_s6';WORK='/root/archive_transfer'
IDS=(61054688,63261329,63415361,HELPER)

def destination_check(c,s):
    verification=remote_json(s,WORK+'/verified.json')
    if verification is None:return False
    assert verification['passed'] and verification['bytes']==240914042237 and verification['files']==1702
    assert verification['manifest_sha256']==sha(BASE/'MANIFEST.json')
    mount=command(c,'findmnt -n -o SOURCE /archive').strip();assert 'V.63649536' in mount
    verification['volume']=VOLUME;verification['mount']=mount;write('direct_archive_verified.json',verification)
    result=remote_json(s,WORK+'/policy_verified.json')
    if result:
        assert result['passed'] and len(result['policies'])==2
        assert all(x['path'].startswith(DEST+'/') for x in result['policies'])
        write('direct_archive_policy_verified.json',result);return True
    failure=remote_json(s,WORK+'/policy_failed.json')
    if failure:raise RuntimeError('Archive policy validation failed: '+str(failure))
    if not (BASE/'direct_policy_launched.json').exists():
        runtime=DEST+'/six4685/runtime'
        # Keep validation helper outside the immutable primary payload.
        s.put(str(ROOT/'scripts/check_s6_archive_playability.py'),WORK+'/policy_check.py')
        launcher="import subprocess,os,json,traceback\nfrom pathlib import Path\nw=Path("+repr(WORK)+")\nenv=os.environ.copy();env['PYTHONPATH']="+repr(runtime)+"\nwith (w/'policy_check.log').open('ab',buffering=0) as log:\n p=subprocess.run(['/venv/main/bin/python',str(w/'policy_check.py'),"+repr(DEST)+",str(w),'--archive-only'],cwd="+repr(runtime)+",env=env,stdout=log,stderr=log)\n if p.returncode:(w/'policy_failed.json').write_text(json.dumps({'exit':p.returncode}))\n"
        with s.open(WORK+'/run_policy_check.py','w') as f:f.write(launcher)
        pid=command(c,'nohup /venv/main/bin/python '+WORK+'/run_policy_check.py > '+WORK+'/policy_launcher.log 2>&1 < /dev/null & echo $!').strip()
        write('direct_policy_launched.json',{'pid':pid,'utc':time.time()})
    return False

def support(c,s):
    directory=BASE/'direct_support';directory.mkdir(exist_ok=True)
    for name in ('restore_s6_archive.py','verify_s6_archive_files.py','check_s6_archive_playability.py','reload_s6_archive_checkpoint.py','transfer_s6_archive_direct.py'):
        shutil.copy2(ROOT/'scripts'/name,directory/name)
    shutil.copy2(ROOT/'docs/explainers/six_ply_archive_restore.md',directory/'RESTORE.md')
    shutil.copy2(BASE/'packages.txt',directory/'packages.txt')
    for name in ('resume_passed.json','policy_verified.json','reload_verified.json','local_preservation_verified.json','direct_archive_verified.json','direct_archive_policy_verified.json','old_policies_verified.json','old_status_difference_verified.json','old_supplement_verified.json'):
        shutil.copy2(BASE/name,directory/name)
    shutil.copy2(ROOT/'artifacts/old_research_backup_20261202/verified.json',directory/'old_research_laptop_verified.json')
    files=[{'path':p.name,'bytes':p.stat().st_size,'sha256':sha(p)} for p in directory.iterdir() if p.is_file() and p.name!='SUPPORT_MANIFEST.json']
    (directory/'SUPPORT_MANIFEST.json').write_text(json.dumps({'files':files},indent=2))
    command(c,'mkdir -p '+DEST+'/support')
    for p in directory.iterdir():s.put(str(p),DEST+'/support/'+p.name)
    for r in files:
        with s.open(DEST+'/support/'+r['path'],'rb') as f:b=f.read()
        assert len(b)==r['bytes'] and hashlib.sha256(b).hexdigest()==r['sha256']
    command(c,'sync -f /archive')
    write('direct_support_verified.json',{'passed':True,'volume':VOLUME,'files':files,'utc':time.time()})

def stop_verified():
    names=['resume_passed','reload_verified','local_preservation_verified','old_policies_verified','old_status_difference_verified','old_supplement_verified','direct_archive_verified','direct_archive_policy_verified','direct_support_verified']
    for name in names:assert json.loads((BASE/(name+'.json')).read_text())['passed'],name
    old=ROOT/'artifacts/old_research_backup_20261202';receipt=json.loads((old/'verified.json').read_text())
    assert receipt['stage']=='archive_verified' and receipt['files']==46583
    audit=json.loads((BASE/'old_status_difference_verified.json').read_text())
    assert audit['independent_source_read_matches'] and receipt['historical_hash_mismatches']==[audit['path']]
    members=json.loads((old/'manifest.json').read_text())['files']
    assert next(r['sha256'] for r in members if r['path']==audit['path'])==audit['sha256']
    supplement=json.loads((old/'supplement_verified.json').read_text())
    assert supplement['passed'] and len(supplement['files'])==1
    for row in supplement['files']:
        p=old/'supplement'/row['path'];assert p.stat().st_size==row['bytes'] and sha(p)==row['sha256']
    archive=old/'old_research_selected.tar.zst';assert archive.stat().st_size==receipt['bytes'] and sha(archive)==receipt['sha256']
    assert any(v['id']==VOLUME for v in json.loads(cli('show','volumes','--raw')))
    write('retirement_certificate.json',{'authorized_action':'stop_only_retain_disks','instances':list(IDS),'volume':VOLUME,
        'path':'/showdown_s6/','primary_manifest_sha256':sha(BASE/'MANIFEST.json'),'old_laptop_archive_sha256':receipt['sha256'],
        'gates':{n:sha(BASE/(n+'.json')) for n in names},'utc':time.time()})
    for i in IDS:
        row=rental(i);assert '5090' in row['gpu_name'] or i==HELPER
        if row.get('actual_status')!='exited':
            result=cli('stop','instance',i);write(f'stop_{i}.json',{'instance':i,'response':result,'utc':time.time()})
    deadline=time.monotonic()+600
    while True:
        rows={r['id']:r for r in json.loads(cli('show','instances','--raw')) if r['id'] in IDS}
        assert set(rows)==set(IDS),'A retained disk disappeared unexpectedly'
        if all(r['actual_status']=='exited' for r in rows.values()):break
        if time.monotonic()>deadline:raise TimeoutError('Stop submitted; awaiting provider confirmation')
        time.sleep(15)
    status('all_three_5090s_stopped_disks_retained',instances=list(IDS),archive_volume=VOLUME,helper_stopped=True)
    note='\n\n## Completed: verified direct archive and laptop backup\n\nThe primary S6 archive is verified on volume **63649536** (`/showdown_s6/`): all1,702 files /240,914,042,237bytes matched SHA-256, both policies passed destination CPU queries, and the original4685 resume/save/reload test passed separately on identical archived bytes. Selected old research is member-hash verified on the laptop. All three5090s plus temporary helper63649537 are STOPPED, with disks RETAINED. Nothing was destroyed. Original volume63635990 is unverified and must not be relied upon. See `retirement_certificate.json` for all gate receipts.\n'
    with (ROOT/'docs/experiments/showdown_rank6/2026-12-02_05-30-00_archive_execution.md').open('a',encoding='utf8') as f:f.write(note)
    p=ROOT/'REMOTE_EXPERIMENTS.md';text=p.read_text(encoding='utf8');p.write_text('# Running experiments on rented machines\n\n**2 December: verified archival complete; three5090s and archive helper STOPPED, disks RETAINED. No destruction authorized pending morning review.**\nCanonical archive: volume63649536, `/showdown_s6/`; old volume63635990 is NOT verified.\nLaptop selected old-research archive and all evaluation records are verified.\nSee `docs/explainers/six_ply_archive_restore.md` and `storage_20261202/retirement_certificate.json`.\n\n'+text.split('\n',1)[1],encoding='utf8')

def main():
    while True:
        try:
            with connect(rental(63415361)) as c,c.open_sftp() as s:old_ok=old_policy_check(c,s)
            with connect(rental(HELPER)) as c,c.open_sftp() as s:
                failure=remote_json(s,WORK+'/failed.json')
                if failure:raise RuntimeError('Direct transfer failed; originals retained: '+str(failure))
                dst_ok=destination_check(c,s)
                progress=remote_json(s,WORK+'/status.json') or {};write('direct_status.json',progress)
                laptop=(ROOT/'artifacts/old_research_backup_20261202/verified.json').exists()
                status('direct_archive_in_progress',destination_verified=dst_ok,old_policy_verified=old_ok,laptop_verified=laptop,transfer=progress)
                if old_ok and dst_ok and laptop:support(c,s);break
        except (OSError,EOFError,paramiko.SSHException,subprocess.TimeoutExpired) as e:status('connection_retry',error=type(e).__name__)
        time.sleep(60)
    stop_verified()

if __name__=='__main__':
    if '--launch' in sys.argv:
        with (BASE/'direct_finalizer.log').open('ab',buffering=0) as log:
            child=subprocess.Popen([sys.executable,'-X','utf8','-u','-m','scripts.finish_s6_direct_archive'],cwd=ROOT,stdout=log,stderr=log,stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
        print(json.dumps({'pid':child.pid}))
    else:
        try:main()
        except Exception:status('failed_sources_retained',error=traceback.format_exc());raise
