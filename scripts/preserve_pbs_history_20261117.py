"""Preserve all remaining historical files while the verified active run resumes."""
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path('/root/liars_poker');OUT=Path('/root/pbs_full_migration_20261117')
KEY='/root/.ssh/pbs_migration_20261117';TARGET='root@54.82.210.84'
SSH=['ssh','-i',KEY,'-p','25136','-o','BatchMode=yes','-o','StrictHostKeyChecking=accept-new',
     '-o','ConnectTimeout=20','-o','ServerAliveInterval=20','-o','ServerAliveCountMax=6']

def event(**kw):
    row=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kw)
    (OUT/'history_status.json').write_text(json.dumps(row,indent=2));print(json.dumps(row),flush=True)

def get(path):
    r=subprocess.run(SSH+[TARGET,'cat '+path],capture_output=True,text=True,timeout=45)
    return json.loads(r.stdout) if r.returncode==0 else {}

def run():
    deadline=time.time()+7200
    while not get('/root/pbs_active_transfer_20261117/pbs_migration_20261117.tar.verified.json').get('extracted'):
        if time.time()>deadline:raise TimeoutError('Active bundle was not verified')
        event(kind='waiting_for_active_verification');time.sleep(30)
    active=get('/root/liars_poker/PBS_MIGRATION_MANIFEST.json')
    full=json.loads((OUT/'manifest.json').read_text())
    for name,entry in active['files'].items():assert full['files'][name]==entry,name
    remaining={name:entry for name,entry in full['files'].items() if name not in active['files']}
    plan=dict(full,files=remaining,active_verified_files=len(active['files']),
              logical_bytes=sum(x['bytes'] for x in remaining.values()),
              total_original_files=len(full['files']))
    (OUT/'remaining_manifest.json').write_text(json.dumps(plan,indent=2))
    # Keep each hardlink group in one shard so rsync -H retains shared storage.
    groups={}
    for name,entry in remaining.items():
        st=(ROOT/name).stat();g=groups.setdefault((st.st_dev,st.st_ino),dict(bytes=st.st_size,names=[]))
        g['names'].append(name)
    shards=[[] for _ in range(16)];loads=[0]*16
    for g in sorted(groups.values(),key=lambda x:x['bytes'],reverse=True):
        i=min(range(16),key=loads.__getitem__);shards[i]+=g['names'];loads[i]+=g['bytes']
    # Relative links are copied as links, never followed to external data.
    for i,name in enumerate(full['symlinks']):shards[i%16].append(name)
    for i,rows in enumerate(shards):(OUT/f'history_{i:02}.files').write_text('\n'.join(sorted(rows))+'\n')
    event(kind='transferring_history',files=len(remaining),active_verified_files=len(active['files']),
          physical_file_bytes=sum(loads),workers=16)
    def transfer(i):
        command=['rsync','-aHS','--partial','--timeout=120','--compress','--compress-choice=zstd',
            '--compress-level=1','--info=progress2,stats2','--files-from='+str(OUT/f'history_{i:02}.files'),
            '-e',' '.join(SSH),str(ROOT)+'/',TARGET+':'+str(ROOT)+'/']
        for attempt in range(8):
            with (OUT/f'history_{i:02}.log').open('a') as f:r=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT)
            if r.returncode==0:
                (OUT/f'history_{i:02}.done').write_text(str(time.time()));return
            time.sleep(10)
        raise RuntimeError(f'History shard {i} failed; partial data retained')
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:list(pool.map(transfer,range(16)))
    subprocess.run(['scp','-i',KEY,'-P','25136','-o','BatchMode=yes',str(OUT/'remaining_manifest.json'),
        str(OUT/'manifest.json'),str(Path(__file__).resolve()),TARGET+':'+str(OUT)+'/'],check=True)
    event(kind='verifying_history')
    subprocess.run(SSH+[TARGET,'/venv/main/bin/python /root/pbs_full_migration_20261117/preserve_pbs_history_20261117.py --verify'],check=True)
    subprocess.run(['scp','-i',KEY,'-P','25136','-o','BatchMode=yes',TARGET+':'+str(OUT)+'/remaining_verified.json',
        str(OUT/'remaining_verified.json')],check=True)
    event(kind='complete',files=len(remaining),active_verified_files=len(active['files']),source_deleted=False)

def verify():
    sys.path.insert(0,str(OUT))
    # Self-contained verification; do not import potentially modified experiment code.
    import hashlib
    plan=json.loads((OUT/'remaining_manifest.json').read_text());bad=[];cache={}
    for name,entry in plan['files'].items():
        p=ROOT/name
        if not p.is_file():bad.append(name);continue
        st=p.stat();key=(st.st_dev,st.st_ino)
        if key not in cache:
            h=hashlib.sha256()
            with p.open('rb') as f:
                while b:=f.read(2**20):h.update(b)
            cache[key]=h.hexdigest()
        if st.st_size!=entry['bytes'] or cache[key]!=entry['sha256']:bad.append(name)
    for name,target in plan['symlinks'].items():
        p=ROOT/name
        if not p.is_symlink() or str(p.readlink())!=target:bad.append(name)
    result=dict(verified=not bad,files=len(plan['files']),active_verified_files=plan['active_verified_files'],
                total_original_files=plan['total_original_files'],mismatches=bad)
    assert result['files']+result['active_verified_files']==result['total_original_files']
    (OUT/'remaining_verified.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
    assert not bad,'Historical files do not yet match; keep source'

if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    if '--verify' in sys.argv:verify()
    elif '--launch' in sys.argv:
        with (OUT/'history_worker.log').open('a') as f:
            p=subprocess.Popen([sys.executable,'-u',__file__],stdin=subprocess.DEVNULL,stdout=f,
                               stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(pid=p.pid)))
    else:
        try:run()
        except Exception as e:event(kind='failed',error=repr(e));raise
