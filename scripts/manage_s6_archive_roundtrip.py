"""Wait for the volume copy and verify a full restore. No deletion/compute rental."""
import hashlib,json,subprocess,sys,time
from pathlib import Path
from scripts.manage_six_g0 import ROOT,rental,connect,command
from scripts.manage_old_research_transfer import client
from vastai.api.storage import copy
BASE=ROOT/'artifacts/six_retirement_plan_20261201/storage_20261202'
REMOTE='/root/liars_poker/artifacts/s6_storage_20261202'
def save(name,obj):
    p=BASE/name;tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(p)
def main():
    with connect(rental(63415361)) as c,c.open_sftp() as s:
        for name in ('MANIFEST.json','packages.txt'):
            s.get(REMOTE+'/payload/'+name,str(BASE/name))
        s.put('scripts/verify_s6_archive_files.py',REMOTE+'/verify.py')
    manifest=json.loads((BASE/'MANIFEST.json').read_text());lastcopy=0;deadline=time.monotonic()+24*3600
    restore_started=False;probe_requested=0
    # The host copy service is shared by transfers involving this contract.
    # Never launch a reverse probe while outbound bulk bytes are advancing.
    # Require six minutes of quiet, and at least ten minutes from monitor start.
    started=time.monotonic();last_outbound=None;last_activity=started
    while time.monotonic()<deadline:
        with connect(rental(63415361)) as c,c.open_sftp() as s:
            counts=json.loads(command(c,'/venv/main/bin/python '+REMOTE+'/verify.py '+REMOTE+'/restore --manifest '+REMOTE+'/payload/MANIFEST.json --sizes-only'))
            good=counts['files'];present=counts['bytes']
            save('roundtrip_status.json',dict(stage='restoring_from_volume',files=good,total_files=len(manifest['files']),bytes=present,total_bytes=manifest['bytes'],utc=time.time()))
            if good==len(manifest['files']):
                # Verification reads only; allow the ~225 GiB hash pass to finish independently.
                launch=REMOTE+'/launch_verify.py'
                with s.open(launch,'w') as f:
                    f.write("import subprocess\nfrom pathlib import Path\np=Path("+repr(REMOTE)+")\nwith (p/'restore_verify.log').open('ab',buffering=0) as log:\n c=subprocess.Popen(['/venv/main/bin/python',str(p/'verify.py'),str(p/'restore'),'--manifest',str(p/'payload/MANIFEST.json')],stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)\nprint(c.pid)\n")
                pid=command(c,'/venv/main/bin/python '+launch).strip();save('roundtrip_status.json',dict(stage='hash_verifying_full_restore',pid=pid,utc=time.time()));return
        # Do not repeatedly copy a live rsync temporary frames file. The saved
        # checkpoint manifest sorts after frames.bin; require its known hash at
        # the destination before launching one full restore.
        if not restore_started:
            row=rental(63415361);outbound=row.get('inet_up_billed')
            if outbound is not None and (last_outbound is None or outbound-last_outbound>10240):
                last_activity=time.monotonic()
            last_outbound=outbound
            ready=False
            with connect(rental(63415361)) as c,c.open_sftp() as s:
                try:
                    with s.open(REMOTE+'/availability/manifest.json','rb') as f:
                        ready=hashlib.sha256(f.read()).hexdigest()=='50bb0e49abe56352ba9f8de734e0f5380d94fd6a7ff2f3ea7cb4a025f5bdebb1'
                except FileNotFoundError:pass
            if not ready:
                save('roundtrip_status.json',dict(stage='awaiting_complete_volume_checkpoint',files=good,total_files=len(manifest['files']),bytes=present,total_bytes=manifest['bytes'],outbound_billed=outbound,outbound_quiet_seconds=time.monotonic()-last_activity,utc=time.time()))
                if time.monotonic()-started>600 and time.monotonic()-last_activity>360 and time.monotonic()-probe_requested>900:
                    copy(client(),'V.63635990','C.63415361','/showdown_s6/six4685/checkpoint/manifest.json',REMOTE+'/availability/')
                    probe_requested=time.monotonic()
                time.sleep(60);continue
            result=copy(client(),'V.63635990','C.63415361','/showdown_s6/',REMOTE+'/restore/')
            while isinstance(result,str):result=json.loads(result)
            assert result.get('success'),'Restore copy request rejected'
            restore_started=True;lastcopy=time.monotonic();save('restore_copy_requested.json',dict(utc=time.time(),source='V.63635990:/showdown_s6/',destination=REMOTE+'/restore/'))
        time.sleep(60)
    raise TimeoutError('Archive restore not complete within 24 hours; originals retained')
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='launch':
        with (BASE/'roundtrip_manager.log').open('ab',buffering=0) as log:
            p=subprocess.Popen([sys.executable,'-u','-m','scripts.manage_s6_archive_roundtrip'],cwd=ROOT,stdout=log,stderr=log,stdin=subprocess.DEVNULL,creationflags=subprocess.CREATE_NO_WINDOW)
        print(json.dumps(dict(pid=p.pid)))
    else:main()
