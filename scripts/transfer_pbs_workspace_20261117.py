"""Preserve the complete research workspace with resumable transfer and hashes.

Run on the source for key/launch, on the destination for verify. Credentials,
Python environments and regenerable bytecode are deliberately outside scope.
No source files are removed. Historical hardlinks and symlinks are preserved.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/root/liars_poker')
OUT = Path('/root/pbs_full_migration_20261117')
KEY = Path('/root/.ssh/pbs_migration_20261117')
HOST = '154.64.230.67'
PORT = '20579'
EXCLUDE = {'.git', '.venv', '__pycache__', '.pytest_cache'}


def event(**kw):
    OUT.mkdir(parents=True, exist_ok=True)
    row = dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()), **kw)
    (OUT/'status.json').write_text(json.dumps(row, indent=2))
    print(json.dumps(row),flush=True)


def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while b:=f.read(2**20): h.update(b)
    return h.hexdigest()


def inventory():
    files={}; links={}; inodes={}; total=0
    for base, dirs, names in os.walk(ROOT, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in EXCLUDE)
        for name in sorted(names+dirs):
            p=Path(base)/name; rel=p.relative_to(ROOT).as_posix()
            if p.is_symlink():
                assert p.resolve().is_relative_to(ROOT), (p,p.readlink())
                links[rel]=str(p.readlink())
            elif p.is_file() and p.suffix!='.pyc':
                assert name not in ('.env','id_rsa','id_ed25519'), p
                st=p.stat(); key=(st.st_dev,st.st_ino)
                if key not in inodes: inodes[key]=digest(p)
                files[rel]=dict(bytes=st.st_size, sha256=inodes[key])
                total+=st.st_size
                if len(files)%1000==0: event(kind='hashing_source', files=len(files),logical_bytes=total)
    data=dict(root=str(ROOT), source_instance=58333403, destination_instance=61054688,
              files=files, symlinks=links, exclusions=sorted(EXCLUDE|{'*.pyc'}),
              logical_bytes=total, unique_inodes=len(inodes))
    (OUT/'manifest.json').write_text(json.dumps(data,indent=2))
    return data


def transfer():
    OUT.mkdir(parents=True,exist_ok=True)
    ssh=['ssh','-i',str(KEY),'-p',PORT,'-o','BatchMode=yes','-o','StrictHostKeyChecking=accept-new',
         '-o','ConnectTimeout=20','-o','ServerAliveInterval=20','-o','ServerAliveCountMax=6']
    target='root@'+HOST
    subprocess.run(ssh+[target,'mkdir -p /root/liars_poker /root/pbs_full_migration_20261117'],check=True)
    # Hash first: the source experiment is paused and the monitor is read-only.
    # Source is paused. Reuse its completed hash manifest on a transport retry.
    data=json.loads((OUT/'manifest.json').read_text()) if (OUT/'manifest.json').exists() else inventory()
    command=['rsync','-aHS','--partial','--timeout=120','--compress','--compress-choice=zstd',
             '--compress-level=1','--info=progress2,stats2','-e',' '.join(ssh)]
    for item in sorted(EXCLUDE): command+=['--exclude',item+'/']
    command+=['--exclude','*.pyc',str(ROOT)+'/',target+':'+str(ROOT)+'/']
    event(kind='transferring',files=len(data['files']),logical_bytes=data['logical_bytes'])
    for attempt in range(5):
        with (OUT/'rsync.log').open('a') as f:
            r=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT)
        if r.returncode==0: break
        event(kind='transfer_retry',attempt=attempt+1,code=r.returncode);time.sleep(10)
    else:raise RuntimeError('rsync did not finish; source remains intact')
    subprocess.run(['scp','-i',str(KEY),'-P',PORT,'-o','BatchMode=yes',str(OUT/'manifest.json'),
        str(Path(__file__).resolve()),target+':'+str(OUT)+'/'],check=True)
    event(kind='verifying_destination',files=len(data['files']))
    subprocess.run(ssh+[target,'/venv/main/bin/python /root/pbs_full_migration_20261117/transfer_pbs_workspace_20261117.py verify'],check=True)
    subprocess.run(['scp','-i',str(KEY),'-P',PORT,'-o','BatchMode=yes',
        target+':'+str(OUT)+'/verified.json',str(OUT/'destination_verified.json')],check=True)
    event(kind='complete',files=len(data['files']),logical_bytes=data['logical_bytes'],
          destination_instance=61054688,source_deleted=False)


def verify():
    data=json.loads((OUT/'manifest.json').read_text());inodes={};mismatch=[]
    for i,(rel,expected) in enumerate(data['files'].items()):
        p=ROOT/rel
        if not p.is_file(): mismatch.append(dict(path=rel,error='missing'));continue
        st=p.stat();key=(st.st_dev,st.st_ino)
        if key not in inodes:inodes[key]=digest(p)
        if st.st_size!=expected['bytes'] or inodes[key]!=expected['sha256']:
            mismatch.append(dict(path=rel,error='checksum_or_size'))
        if i%2000==0:event(kind='verifying',files=i,total=len(data['files']))
    for rel,link in data['symlinks'].items():
        p=ROOT/rel
        if not p.is_symlink() or str(p.readlink())!=link:mismatch.append(dict(path=rel,error='symlink'))
    result=dict(verified=not mismatch,files=len(data['files']),symlinks=len(data['symlinks']),
                logical_bytes=data['logical_bytes'], mismatches=mismatch,
                utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    (OUT/'verified.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)
    if mismatch:raise RuntimeError('Migration verification failed; keep source')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['key','launch','transfer','verify']);a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if a.action=='key':
        if not KEY.exists():subprocess.run(['ssh-keygen','-q','-t','ed25519','-N','','-f',str(KEY)],check=True)
        print(KEY.with_suffix('.pub').read_text().strip())
    elif a.action=='launch':
        with (OUT/'worker.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u',__file__,'transfer'],stdin=subprocess.DEVNULL,
                stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        event(kind='launched',pid=child.pid)
    elif a.action=='transfer':
        try:transfer()
        except Exception as exc:
            event(kind='failed',error=repr(exc));raise
    else:verify()
