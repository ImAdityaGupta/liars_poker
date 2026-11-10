"""Compare useful records to verified backups, and archive only missing versions."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile

ROOT=Path(__file__).resolve().parents[1]
LOCAL=ROOT/'artifacts/cfr69_rho_cleanup_20261029'
REMOTE=ROOT/'archive_receipts/rho_cleanup_20261029'
TEXT={'.json','.jsonl','.csv','.md','.txt','.log','.png','.svg'}
SKIP={'roots','root_cache','snapshots','__pycache__','blocks','shards','cache'}
NOISY={'dashboard.log','monitor.log','publisher.log','cloudflared.log'}

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()

def prepare():
    folder=ROOT/'artifacts/cfr69_completed_archive_20261027'
    index=json.loads((folder/'index.json').read_text())
    known={}
    for bundle in index['bundles']:
        path=folder/Path(bundle['archive']).name
        receipt=json.loads(path.with_name(path.name+'.verified.json').read_text())
        assert path.stat().st_size==bundle['bytes']==receipt['bytes']
        assert bundle['sha256']==receipt['sha256']
        for row in bundle['members']:known.setdefault(row['path'],[]).append(row['sha256'])
    for row in index.get('existing_local',[]):
        path=ROOT/row['path']
        if path.is_file() and path.stat().st_size==row['bytes']:
            known.setdefault(row['path'],[]).append(sha(path))
    (LOCAL/'known_records.json').write_text(json.dumps(known))
    print(json.dumps(dict(known_paths=len(known))))

def compare():
    known=json.loads((REMOTE/'known_records.json').read_text())
    rho=json.loads((ROOT/'artifacts/cfr69_rho_archive_20261029/manifest.json').read_text())
    for name,row in rho['members'].items():known.setdefault(name,[]).append(row['sha256'])
    missing=[];same=0
    for run in sorted((ROOT/'artifacts').iterdir()):
        if not run.is_dir() or run.is_symlink() or any(s in run.name for s in ('archive','archival')):continue
        for directory,dirs,files in os.walk(run):
            # Preserve table/column headers, never enumerate per-leaf/cache metadata.
            parent=Path(directory)
            column=parent.name.startswith(('column_','leaf_table','table_'))
            if column:dirs[:]=[]
            else:dirs[:]=[d for d in dirs if d not in SKIP and not d.startswith('snapshot_')]
            for name in files:
                p=parent/name
                if column and p.suffix!='.json':continue
                if p.is_symlink() or p.suffix.lower() not in TEXT or name in NOISY:continue
                if name.startswith('cleanup') or name.endswith('.ssh.log'):continue
                relative=p.relative_to(ROOT).as_posix();digest=sha(p)
                if digest in known.get(relative,[]):same+=1;continue
                missing.append(dict(path=relative,bytes=p.stat().st_size,sha256=digest,
                                    reason='changed' if relative in known else 'not_in_verified_archives'))
    plan=dict(unchanged_skipped=same,missing=missing,source_bytes=sum(r['bytes'] for r in missing))
    (REMOTE/'missing_plan.json').write_text(json.dumps(plan,indent=2))
    print(json.dumps(dict(unchanged_skipped=same,missing_files=len(missing),source_bytes=plan['source_bytes'],
                         largest=sorted(missing,key=lambda r:-r['bytes'])[:12])),flush=True)

def pack():
    plan=json.loads((REMOTE/'missing_plan.json').read_text())
    assert plan['source_bytes']<100*1024**2,'Review selection: exceeds 100MiB raw cap'
    target=REMOTE/'missing_records.tar.gz'
    assert not target.exists()
    with tarfile.open(target,'w:gz',compresslevel=6,dereference=True) as tar:
        for row in plan['missing']:
            p=ROOT/row['path'];assert sha(p)==row['sha256']
            tar.add(p,arcname=row['path'],recursive=False)
        tar.add(REMOTE/'missing_plan.json',arcname='missing_records_manifest.json')
        tar.add(REMOTE/'stopped_services.json',arcname='stopped_services.json')
    with tarfile.open(target,'r:gz') as tar:
        for row in plan['missing']:
            h=hashlib.sha256();f=tar.extractfile(row['path'])
            for b in iter(lambda:f.read(1024**2),b''):h.update(b)
            assert h.hexdigest()==row['sha256']
    result=dict(archive=str(target),bytes=target.stat().st_size,sha256=sha(target),
                files=len(plan['missing']),source_bytes=plan['source_bytes'])
    (REMOTE/'missing_result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','compare','pack'])
    args=p.parse_args();globals()[args.mode]()
