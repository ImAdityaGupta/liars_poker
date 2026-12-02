"""Narrow archival checks and deployment; source rentals are never destroyed here."""
import argparse,json,shlex,time
from pathlib import Path
from scripts.manage_six_g0 import connect,rental,command
BASE=Path('artifacts/six_retirement_plan_20261201/storage_20261202')
REMOTE='/root/liars_poker/artifacts/s6_storage_20261202'

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['inspect','smoke','reload','get']);a=p.parse_args()
    with connect(rental(63415361)) as c,c.open_sftp() as s:
        if a.action=='smoke':
            print(command(c,'pgrep -af run_pbs_uniform_six || true'))
            s.put('scripts/restore_s6_archive.py',REMOTE+'/restore_s6_archive.py')
            launch="import subprocess\nfrom pathlib import Path\np=Path("+repr(REMOTE)+")\nwith (p/'relocation_launch.log').open('ab',buffering=0) as log:\n c=subprocess.Popen(['/venv/main/bin/python',str(p/'restore_s6_archive.py'),str(p/'payload'),str(p/'relocation_smoke'),'--smoke'],stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)\nprint(c.pid)\n"
            with s.open(REMOTE+'/launch_relocation.py','w') as f:f.write(launch)
            print(command(c,'/venv/main/bin/python '+REMOTE+'/launch_relocation.py'))
        elif a.action=='reload':
            with s.open(REMOTE+'/relocation_smoke/resume_passed.json') as f:assert json.load(f)['passed']
            runtime=REMOTE+'/relocation_smoke/runtime'
            for name in ('check_s6_archive_playability.py','reload_s6_archive_checkpoint.py'):
                s.put('scripts/'+name,runtime+'/scripts/'+name)
            launch="import subprocess,os\nfrom pathlib import Path\np=Path("+repr(REMOTE)+")\nr=p/'relocation_smoke/runtime'\ne=os.environ.copy();e['LD_LIBRARY_PATH']='/usr/lib/x86_64-linux-gnu:'+e.get('LD_LIBRARY_PATH','')\nwith (p/'relocation_smoke/validation.log').open('ab',buffering=0) as log:\n subprocess.run(['/venv/main/bin/python','-u','-m','scripts.check_s6_archive_playability',str(p/'payload'),str(p/'relocation_smoke')],cwd=r,env=e,stdout=log,stderr=log,check=True)\n subprocess.run(['/venv/main/bin/python','-u','-m','scripts.reload_s6_archive_checkpoint',str(p/'relocation_smoke')],cwd=r,env=e,stdout=log,stderr=log,check=True)\n"
            with s.open(REMOTE+'/run_validation.py','w') as f:f.write(launch)
            print(command(c,'nohup /venv/main/bin/python '+REMOTE+'/run_validation.py > '+REMOTE+'/validation_launcher.log 2>&1 < /dev/null & echo $!'))
        elif a.action=='get':
            for rel in ['restore_verified.json','staging_complete.json','relocation_smoke/resume_passed.json','relocation_smoke/restore.json','relocation_smoke/policy_verified.json','relocation_smoke/reload_verified.json']:
                try:s.get(REMOTE+'/'+rel,str(BASE/Path(rel).name));print('Downloaded '+rel)
                except FileNotFoundError:print('Not present: '+rel)
        else:
            for rel in ['restore_verified.json','restore_hash_progress.json','relocation_smoke/resume_passed.json','relocation_smoke/reload_verified.json','relocation_smoke/validation.log','validation_launcher.log','relocation_smoke/runtime/artifacts/pbs_uniform_six_20261129/production_uniform6_fixed10m_20261130/status.json']:
                try:
                    with s.open(REMOTE+'/'+rel) as f:
                        n=f.stat().st_size;f.seek(max(0,n-4000));print(rel+': '+f.read().decode())
                except FileNotFoundError:pass
            print(command(c,'du -sh '+REMOTE+'/restore '+REMOTE+'/relocation_smoke 2>/dev/null; df -h /root/liars_poker; pgrep -af rsync || true'))
            for sub in ('restore/six2580','restore/six4685/checkpoint','availability'):
                try:print(sub,[(x.filename,x.st_size) for x in s.listdir_attr(REMOTE+'/'+sub)])
                except FileNotFoundError:pass
if __name__=='__main__':main()
