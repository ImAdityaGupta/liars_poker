"""Explicitly authorized Nov 24 cache cleanup; preserve scored and terminal data."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import torch

ROOT=Path('/root/liars_poker').resolve()
LAB=ROOT/'artifacts/pbs_sog_learning_lab_20261121'
EVAL=LAB/'matrix_block_d1_20261124/block_M_ownD1'
OUT=LAB/'cleanup_20261124'
TARGETS=[LAB/'matrix_block_d1_20261124/smoke_174e831b',
         LAB/'matrix_block_d1_20261124/smoke_1d4c7145',
         LAB/'matrix_blocks_20261123/smoke_block_M_64',
         LAB/'five_search_20261124/smoke',
         EVAL/'opening_checkpoint.pt', EVAL/'particles']

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def clean(v):
    if isinstance(v,torch.Tensor):return v.tolist()
    if isinstance(v,dict):return {k:clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [clean(x) for x in v]
    if hasattr(v,'item'):return v.item()
    return v

def main(apply):
    OUT.mkdir(exist_ok=True)
    for p in TARGETS:
        assert p.resolve().is_relative_to(LAB.resolve()) and not p.is_symlink()
    if not apply:
        torch.set_num_threads(1)
        terminal=[]
        for p in sorted((EVAL/'states').glob('*.pt')):
            s=torch.load(p,map_location='cpu',weights_only=False)
            if s.get('done'):
                terminal.append(dict(id=p.stem,**clean({k:s[k] for k in
                    ('job','score','controls','actions','plies','blocks','opening_draw') if k in s})))
        (EVAL/'retained_terminal_outcomes.json').write_text(json.dumps(dict(
            note='Includes opening-only terminals. Do not pool selectively completed games into an unconditional win-rate estimate.',
            outcomes=terminal)))
        kept=[p for p in EVAL.rglob('*') if p.is_file() and not any(p==t or t in p.parents for t in TARGETS)]
        hashes={str(p.relative_to(ROOT)):digest(p) for p in kept}
        (OUT/'preserved_sha256.json').write_text(json.dumps(hashes,indent=2))
        archive=OUT/'call_m_results.tar.gz'
        with tarfile.open(archive,'w:gz') as tar:
            for p in kept:
                if p.suffix=='.json':tar.add(p,arcname=str(p.relative_to(EVAL)))
            tar.add(OUT/'preserved_sha256.json',arcname='preserved_sha256.json')
        info=dict(archive_sha256=digest(archive),archive_bytes=archive.stat().st_size,
                  scored_records=len(list((EVAL/'records').glob('*.json'))),terminal_outcomes=len(terminal),
                  preserved_files=len(kept),targets=[str(p) for p in TARGETS])
        (OUT/'prepared.json').write_text(json.dumps(info,indent=2));print(json.dumps(info))
    else:
        hashes=json.loads((OUT/'preserved_sha256.json').read_text())
        for name,h in hashes.items():assert digest(ROOT/name)==h,name
        before=shutil.disk_usage(ROOT).free
        for p in TARGETS:
            if p.is_dir():shutil.rmtree(p)
            elif p.exists():p.unlink()
        for name,h in hashes.items():assert digest(ROOT/name)==h,name
        info=dict(freed_gib=(shutil.disk_usage(ROOT).free-before)/2**30,
                  free_gib=shutil.disk_usage(ROOT).free/2**30,preserved_files_verified=len(hashes))
        (OUT/'completed.json').write_text(json.dumps(info,indent=2));print(json.dumps(info))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--apply',action='store_true');main(p.parse_args().apply)
