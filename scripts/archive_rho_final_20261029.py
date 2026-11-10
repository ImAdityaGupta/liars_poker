"""Stream the approved final rho policies and evidence into a verified archive.

No deletion, checkpoint inclusion, continuation-table inclusion, or download.
"""
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import time

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/cfr69_rho_archive_20261029'
META=ROOT/'artifacts/cfr69_rho_meta_20261026'
EXT=ROOT/'artifacts/cfr69_rho07_extended_20261028'
DIAG=ROOT/'artifacts/cfr69_rho07_5k_diagnostic_20261028'
TEXT={'.json','.jsonl','.log','.md','.csv','.txt'}
files={}

def add(path,group):
    if path.is_file() and not path.is_symlink():
        rel=path.relative_to(ROOT).as_posix()
        assert group=='source' or 'checkpoint' not in path.name.lower(),rel
        files[rel]=dict(group=group,bytes=path.stat().st_size)

def tree(path,group):
    for p in path.rglob('*'):add(p,group)

def records(path):
    for directory,dirs,names in os.walk(path):
        parent=Path(directory)
        # Never traverse continuation blocks or duplicate policy snapshots.
        keep=[]
        for name in dirs:
            if name.startswith(('column_','snapshot_')) or name in ('seed_s','__pycache__'):
                if name.startswith('column_'):
                    for p in (parent/name).glob('*.json'):add(p,'records')
                    for name2 in ('header.json','complete.json'):
                        add(parent/name/'column'/name2,'records')
            else:keep.append(name)
        dirs[:]=keep
        for name in names:
            p=parent/name
            if 'checkpoint' in name.lower():continue
            if p.suffix in TEXT:add(p,'records')
            elif p.suffix in ('.npy','.npz') and p.stat().st_size<64*2**20:
                add(p,'evaluation_samples_and_attackers')

class HashReader:
    def __init__(self,f):self.f=f;self.h=hashlib.sha256()
    def read(self,n):
        b=self.f.read(n);self.h.update(b);return b

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()

def main():
    OUT.mkdir(exist_ok=True)
    archive=OUT/'rho_policies_evidence.tar.zst'
    assert not archive.exists(),'Archive already exists; do not replace it'
    chosen=[]
    for i in range(1,9):
        path=META/f'solve_rho{i:02d}/snapshot_02000'
        for name in ('complete.json','p2_first.npy','p2_second_packed.npy'):assert (path/name).is_file()
        tree(path,'policies');chosen.append(path.relative_to(ROOT).as_posix())
    for update in (2000,5000):
        path=EXT/f'solve_rho07/snapshot_{update:05d}'
        for name in ('complete.json','p2_first.npy','p2_second_packed.npy'):assert (path/name).is_file()
        tree(path,'policies');chosen.append(path.relative_to(ROOT).as_posix())
    # Tiny neural suffix makes the ten rho policies independently playable.
    suffix=ROOT/'artifacts/cfr69_hybrid_both_20261026/snapshots/00013500i/average_policy'
    tree(suffix,'suffix')
    for root in (META,EXT,DIAG,ROOT/'artifacts/cfr69_rho_tensor_precision_20261028',
                 ROOT/'artifacts/cfr69_m_tensor_precision_20261028'):
        records(root)
    for name in ('liars_poker','scripts','tests','configs'):
        for directory,dirs,names in os.walk(ROOT/name):
            dirs[:]=[d for d in dirs if d not in ('__pycache__','node_modules','.git')]
            for filename in names:
                p=Path(directory)/filename
                if p.suffix in ('.py','.cpp','.c','.h','.sh','.ps1','.json','.toml','.yaml'):
                    add(p,'source')
    for name in ('pyproject.toml','requirements.txt'):add(ROOT/name,'source')
    env={d.metadata['Name']:d.version for d in importlib.metadata.distributions() if d.metadata['Name']}
    (OUT/'environment.json').write_text(json.dumps(env,indent=2))
    add(OUT/'environment.json','environment')
    notes='''# Final rho archive, 29 October 2026

Contents: final 2,000-update policies rho01-rho08; reconstructed rho07 extension
snapshots at 2,000 and 5,000; S13500 neural suffix; logs/configuration; saved
optimized attackers and evaluation samples; actual VM source and package versions.
Original rho07 2k and reconstructed rho07 2k are DISTINCT and both are retained.

No resumable checkpoints or continuation values. This is a playable-policy and
evidence archive; it cannot directly resume training. Intermediate policies whose
scores remain in the evidence are deliberately omitted.

Restore into a repository root preserving relative paths, e.g.:
  zstd -dc rho_policies_evidence.tar.zst | tar -xf -
Review archived code before overwriting a newer checkout. Policy tables plus the
included S neural suffix support the R/rho policy adapter in
scripts/cfr69_r_tensor_eval.py; scripts/run_cfr69_rho_tensor_precision.py shows
the exact suffix/snapshot/early-policy arguments and verifies input hashes.
To replay the final optimized attacker use snapshot_05000 from the extended run
and cfr69_rho07_5k_diagnostic_20261028/optimized_early/early_policy.npz.

R06+B, M10+B, Mu11+S1 and the full original S composite are dependencies only
for historical-control replays. Their policies are in existing verified laptop
archives cfr69_completed_archive_20261027 and cfr69_mu_archive_20261027; they
are not duplicated here. Code/configuration may contain old absolute VM paths;
use the preserved relative paths or rebase to the restored repository root.

The embedded manifest lists each member's size and SHA-256. Archive creation
uses bounded-memory streaming; a second streaming pass verifies every member.
No source artifacts were removed. A verified VM archive is NOT a laptop backup
until it has been downloaded and its hash verified there.
'''
    (OUT/'RESTORE.md').write_text(notes);add(OUT/'RESTORE.md','documentation')
    totals={}
    for m in files.values():totals[m['group']]=totals.get(m['group'],0)+m['bytes']
    raw=sum(totals.values())
    assert shutil.disk_usage(OUT).free>raw+2*2**30,'Not enough archive headroom'
    plan=dict(selected_snapshots=chosen,files=len(files),source_bytes=raw,group_bytes=totals)
    (OUT/'plan.json').write_text(json.dumps(plan,indent=2));print(json.dumps(plan),flush=True)
    started=time.time();stage=archive.with_suffix('.zst.partial')
    assert not stage.exists(),'Inspect partial archive before retrying'
    proc=subprocess.Popen(['zstd','-q','-6','-T2','-o',str(stage)],stdin=subprocess.PIPE)
    try:
        with tarfile.open(fileobj=proc.stdin,mode='w|') as tar:
            for index,(rel,meta) in enumerate(sorted(files.items())):
                p=ROOT/rel
                with p.open('rb') as f:
                    reader=HashReader(f);info=tar.gettarinfo(str(p),arcname=rel)
                    assert info.size==meta['bytes']
                    tar.addfile(info,reader);meta['sha256']=reader.h.hexdigest()
                if index%200==0:print(json.dumps(dict(stage='compressing',files=index,total=len(files))),flush=True)
            manifest=dict(**plan,members=files,created=time.time())
            raw_manifest=json.dumps(manifest,indent=2).encode()
            info=tarfile.TarInfo('artifacts/cfr69_rho_archive_20261029/manifest.json');info.size=len(raw_manifest)
            tar.addfile(info,io.BytesIO(raw_manifest))
        proc.stdin.close()
        assert proc.wait()==0,'Compression failed'
    finally:
        if proc.poll() is None:proc.kill();proc.wait()
    print('Verifying all archived members...',flush=True)
    proc=subprocess.Popen(['zstd','-dq','-c',str(stage)],stdout=subprocess.PIPE)
    seen=set()
    try:
        with tarfile.open(fileobj=proc.stdout,mode='r|') as tar:
            for member in tar:
                if member.name not in files:
                    assert member.name.endswith('/manifest.json')
                    continue
                h=hashlib.sha256();f=tar.extractfile(member)
                for b in iter(lambda:f.read(2**20),b''):h.update(b)
                assert h.hexdigest()==files[member.name]['sha256'],member.name
                seen.add(member.name)
        # Drain tar padding to avoid a decompressor SIGPIPE.
        while proc.stdout.read(2**20):pass
        proc.stdout.close();assert proc.wait()==0
        assert seen==set(files)
    finally:
        if proc.poll() is None:proc.kill();proc.wait()
    stage.replace(archive)
    (OUT/'manifest.json').write_bytes(raw_manifest)
    result=dict(archive=str(archive),archive_bytes=archive.stat().st_size,
                archive_gib=archive.stat().st_size/2**30,source_bytes=raw,
                sha256=digest(archive),files_verified=len(seen),seconds=time.time()-started,
                status='verified_on_vm_not_downloaded')
    (OUT/'result.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)

if __name__=='__main__':main()
