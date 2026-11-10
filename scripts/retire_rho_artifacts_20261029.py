"""Authorized rho VM retirement: stop legacy services, archive records, then gated cleanup.

The capture phase never deletes artifacts. Cleanup requires the laptop's verified
archive receipt, and only deletes the captured direct children of artifacts/.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tarfile
import time
import zstandard as zstd

ROOT=Path('/root/liars_poker')
ART=ROOT/'artifacts'
OUT=ROOT/'archive_receipts/rho_cleanup_20261029'
TEXT={'.json','.jsonl','.log','.md','.csv','.txt','.yaml','.yml','.toml','.html','.svg','.png'}

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()

def save(name,data):
    (OUT/name).write_text(json.dumps(data,indent=2))

def stop_services():
    # Only the legacy publishers/monitors, plus their dedicated tmux sessions.
    sessions=subprocess.run(['tmux','list-sessions','-F','#{session_name}'],capture_output=True,text=True)
    previous=json.loads((OUT/'stopped_services.json').read_text()) if (OUT/'stopped_services.json').exists() else {}
    stopped=previous.get('sessions',[])
    for name in sessions.stdout.splitlines():
        if name.endswith('_publish') or 'dashboard' in name or name in ('rho_monitor_5k_diagnostic','dash-public'):
            assert name.startswith(('cfr69_','rho_')) or name=='dash-public',name
            subprocess.run(['tmux','kill-session','-t',name],check=True)
            stopped.append(name)
    time.sleep(2)
    # Fail closed if any experiment worker remains; idle interactive shells are OK.
    remaining=[]
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:args=p.read_bytes().decode().split('\0')
        except (OSError,UnicodeError):continue
        if args and 'python' in Path(args[0]).name and int(p.parent.name)!=os.getpid():
            scripts=[x for x in args[1:] if x.endswith('.py')]
            if scripts:remaining.append(dict(pid=int(p.parent.name),script=scripts[0]))
    orphans=[]
    for row in remaining:
        name=Path(row['script']).name
        assert name.startswith(('monitor_cfr69_','publish_cfr69_','publish_cfr_plus_69_')),remaining
        os.kill(row['pid'],signal.SIGTERM)
        orphans.append(row)
    time.sleep(2)
    alive=[r for r in orphans if Path('/proc',str(r['pid']),'cmdline').exists()
           and Path('/proc',str(r['pid']),'cmdline').read_bytes()]
    save('stopped_services.json',dict(sessions=stopped,orphan_processes=orphans,
                                    remaining_python=alive,time=time.time()))
    assert not alive,alive
    return stopped

def inventory():
    rows=[]
    for directory,dirs,files in os.walk(ART,followlinks=False):
        for name in files:
            p=Path(directory)/name
            if p.is_symlink():continue
            s=p.stat()
            rows.append(dict(path=p.relative_to(ROOT).as_posix(),bytes=s.st_size,
                             blocks_bytes=s.st_blocks*512,mtime_ns=s.st_mtime_ns))
    return rows

def capture():
    OUT.mkdir(parents=True,exist_ok=True)
    assert not (OUT/'catchup.tar.zst').exists(),'Capture already exists; inspect before repeating'
    stopped=stop_services()
    rows=inventory()
    selected=[]
    for row in rows:
        p=ROOT/row['path']
        evidence=any(word in row['path'].lower() for word in ('eval','replay','optimized_early','precision','benchmark'))
        if p.suffix.lower() in TEXT or (p.suffix in ('.npz','.npy') and evidence and row['bytes']<=32*1024**2):
            selected.append(row)
    size=sum(r['bytes'] for r in selected)
    assert size<8*1024**3,('Catch-up unexpectedly large',size)
    plan=dict(created=time.time(),artifact_entries=sorted(p.name for p in ART.iterdir()),
              inventory=rows,selected=selected,source_bytes=size,
              before_disk=shutil.disk_usage(ROOT)._asdict(),stopped_sessions=stopped)
    save('plan.json',plan)
    print(json.dumps(dict(files=len(selected),source_bytes=size,stopped_sessions=len(stopped))),flush=True)
    archive=OUT/'catchup.tar.zst'
    with archive.open('xb') as f,zstd.ZstdCompressor(level=5,threads=2).stream_writer(f) as compressed:
        with tarfile.open(fileobj=compressed,mode='w|') as tar:
            for row in selected:
                p=ROOT/row['path'];row['sha256']=digest(p)
                tar.add(p,arcname=row['path'],recursive=False)
            for name in ('plan.json','stopped_services.json'):
                tar.add(OUT/name,arcname='archive_receipts/rho_cleanup_20261029/'+name)
            raw=json.dumps(dict(selected=selected),indent=2).encode()
            info=tarfile.TarInfo('archive_receipts/rho_cleanup_20261029/manifest.json');info.size=len(raw)
            tar.addfile(info,io.BytesIO(raw))
    verify_archive()

def verify_archive():
    archive=OUT/'catchup.tar.zst'
    actual={};manifest=None
    with archive.open('rb') as f,zstd.ZstdDecompressor().stream_reader(f) as decompressed:
        with tarfile.open(fileobj=decompressed,mode='r|') as tar:
            for member in tar:
                if member.name=='archive_receipts/rho_cleanup_20261029/manifest.json':
                    manifest=json.load(tar.extractfile(member));continue
                if member.islnk():
                    assert member.linkname in actual,member.linkname
                    actual[member.name]=actual[member.linkname]
                    continue
                if not member.isfile():continue
                h=hashlib.sha256();stream=tar.extractfile(member)
                for b in iter(lambda:stream.read(1024**2),b''):h.update(b)
                actual[member.name]=h.hexdigest()
        while decompressed.read(1024**2):pass
    assert manifest is not None
    selected=manifest['selected']
    for row in selected:assert actual[row['path']]==row['sha256'],row['path']
    result=dict(archive=str(archive),bytes=archive.stat().st_size,sha256=digest(archive),
                files=len(selected),source_bytes=sum(r['bytes'] for r in selected),status='verified_on_vm')
    save('result.json',result)
    print(json.dumps(result),flush=True)

def cleanup():
    assert ROOT.resolve()==Path('/root/liars_poker')
    assert ART.resolve()==ROOT/'artifacts' and not ART.is_symlink()
    plan=json.loads((OUT/'plan.json').read_text())
    meta=json.loads((OUT/'missing_result.json').read_text())
    evidence=json.loads((OUT/'approved_laptop_backups.json').read_text(encoding='utf-8-sig'))
    receipts={r['archive']:r for r in evidence['backups']}
    for name in ('rho_policies_evidence.tar.zst','policies.tar.zst','records_code_research.tar.zst',
                 'hybrid_resume.tar.zst','mu_snapshots_logs_resume.tar.zst','missing_records.tar.gz'):
        assert receipts[name]['verified'] and receipts[name]['bytes']>0
    receipt=receipts['missing_records.tar.gz']
    assert receipt['bytes']==meta['bytes'] and receipt['sha256']==meta['sha256']
    assert receipts['rho_policies_evidence.tar.zst']['sha256']=='ef38057e68b271da744c51306516375d7f2c39a45256f7be6db1f699158eb1a3'
    assert sorted(p.name for p in ART.iterdir())==plan['artifact_entries'],'Artifact scope changed'
    old={r['path']:r for r in plan['inventory']}
    now={r['path']:r for r in inventory()}
    changes=[name for name in set(old)|set(now) if old.get(name)!=now.get(name)]
    assert not changes,('Artifacts changed after capture; inspect before deleting',changes[:20])
    assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:args=p.read_bytes().decode().split('\0')
        except (OSError,UnicodeError):continue
        assert not (args and 'python' in Path(args[0]).name and int(p.parent.name)!=os.getpid()),args[:2]
    before=shutil.disk_usage(ROOT)
    removed=[]
    print('Backup gates and unchanged artifact inventory passed; deleting approved artifacts.',flush=True)
    for name in plan['artifact_entries']:
        assert Path(name).name==name and name not in ('.','..')
        p=ART/name
        assert p.parent.resolve()==ART
        if p.is_symlink() or p.is_file():p.unlink()
        else:
            assert p.resolve().parent==ART
            shutil.rmtree(p)
        removed.append(name)
        if len(removed)%25==0:print(json.dumps(dict(removed_entries=len(removed),total=len(plan['artifact_entries']))),flush=True)
    # Discard the abandoned duplicate catch-up archive; the small addendum is verified.
    abandoned=OUT/'catchup.tar.zst'
    if abandoned.exists():
        assert abandoned.resolve().parent==OUT.resolve() and not abandoned.is_symlink()
        abandoned.unlink()
    result=dict(removed=removed,before_disk=before._asdict(),after_disk=shutil.disk_usage(ROOT)._asdict(),
                artifacts_empty=not any(ART.iterdir()),time=time.time(),catchup_sha256=meta['sha256'])
    save('cleanup_result.json',result)
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['capture','verify','cleanup'])
    args=parser.parse_args()
    {'capture':capture,'verify':verify_archive,'cleanup':cleanup}[args.mode]()
