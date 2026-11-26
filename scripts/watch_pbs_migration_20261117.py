"""Local verification watcher: stop the authorized old GPU only after preservation.

Runs with the laptop's existing credentials; none are sent to either VM.
"""
import json
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/pbs_migration_20261117';OUT.mkdir(parents=True,exist_ok=True)
KEY=str(Path.home()/'.ssh/arena_key')
SSH=['ssh','-i',KEY,'-p','25136','-o','BatchMode=yes','-o','ConnectTimeout=15',
     '-o','StrictHostKeyChecking=accept-new','root@ssh7.vast.ai']
VAST=str(ROOT/'.venv/Scripts/vastai.exe')

def get(path):
    try:
        r=subprocess.run(SSH+['cat '+path],capture_output=True,text=True,timeout=40)
        return json.loads(r.stdout) if r.returncode==0 else {}
    except (subprocess.TimeoutExpired,ValueError):return {}

def save(**kw):
    row=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
    (OUT/'watcher.json').write_text(json.dumps(row,indent=2))

deadline=time.time()+12*3600
while time.time()<deadline:
    active=get('/root/pbs_active_transfer_20261117/pbs_migration_20261117.tar.verified.json')
    history=get('/root/pbs_full_migration_20261117/remaining_verified.json')
    recovery=get('/root/pbs_full_migration_20261117/recovery.json')
    save(kind='waiting',active=active,history=history,recovery=recovery)
    if active.get('verified') and active.get('extracted') and history.get('verified'):
        assert history['files']+history['active_verified_files']==history['total_original_files']
        assert active['files']==history['active_verified_files']
        for name,data in [('active_verified.json',active),('history_verified.json',history),('recovery.json',recovery)]:
            (OUT/name).write_text(json.dumps(data,indent=2))
        for name in ('manifest.json','remaining_manifest.json'):
            subprocess.run(['scp','-i',KEY,'-P','25136','-o','BatchMode=yes','-o','ConnectTimeout=15',
                'root@ssh7.vast.ai:/root/pbs_full_migration_20261117/'+name,str(OUT/name)],timeout=300,check=True)
        # Explicit user permission: stop old B 58333403 and retain its disk.
        r=subprocess.run([VAST,'stop','instance','58333403','--raw'],capture_output=True,text=True,timeout=60)
        (OUT/'stop_old_result.txt').write_text(r.stdout+r.stderr)
        if r.returncode:save(kind='stop_failed',code=r.returncode);raise SystemExit(r.returncode)
        for attempt in range(20):
            r=subprocess.run([VAST,'show','instances','--raw'],capture_output=True,text=True,timeout=60,check=True)
            old=next(v for v in json.loads(r.stdout) if v['id']==58333403)
            if old.get('cur_state')=='stopped':
                save(kind='complete',old_instance=58333403,old_stopped=True,disk_retained=True,
                     verified_files=history['total_original_files'],replacement=61054688)
                raise SystemExit(0)
            time.sleep(15)
        save(kind='stop_requested_not_yet_confirmed');raise SystemExit(1)
    time.sleep(60)
save(kind='timeout',source_retained=True)
