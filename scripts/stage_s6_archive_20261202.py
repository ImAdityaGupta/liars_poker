"""Read-only source selection into a hardlinked, independently catalogued archive.

Run on the production source. Does not load tensors, change checkpoints, or train.
"""
import hashlib,json,os,subprocess,time
from pathlib import Path
ROOT=Path('/root/liars_poker')
OUT=ROOT/'artifacts/s6_storage_20261202'
DEST=OUT/'payload'
PROD=ROOT/'artifacts/pbs_uniform_six_20261129/production_uniform6_fixed10m_20261130'
RUNTIME=ROOT/'artifacts/pbs_uniform_six_20261129/runtimes/production_uniform6_1tb_20261201'
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
    return h.hexdigest()
def main():
    OUT.mkdir(parents=True,exist_ok=True);DEST.mkdir(exist_ok=True)
    files=[]
    def add(src,rel):
        assert src.is_file() and not src.is_symlink(),src
        dst=DEST/rel;dst.parent.mkdir(parents=True,exist_ok=True)
        if dst.exists():assert os.path.samefile(src,dst)
        else:os.link(src,dst)
        files.append((src,rel))
    chk=ROOT/'artifacts/pbs_six_closeout_20261201/source_checkpoint'
    assert digest(chk/'manifest.json')=='50bb0e49abe56352ba9f8de734e0f5380d94fd6a7ff2f3ea7cb4a025f5bdebb1'
    for name in ('frames.bin','solver.pt','environment.pt','manifest.json'):add(chk/name,'six4685/checkpoint/'+name)
    for name in ('upper.trace','trace.json','growth_0001.json.zst','upper_1.pt.zst','environment.json','launch.json','source.json','execution.json'):
        add(PROD/name,'six4685/production/'+name)
    for folder,prefix in ((PROD/'fixed_topology','six4685/production/fixed_topology'),(RUNTIME,'six4685/runtime')):
        for p in sorted(folder.rglob('*')):
            if p.is_file() and not p.is_symlink() and '__pycache__' not in p.parts:
                add(p,prefix+'/'+p.relative_to(folder).as_posix())
    add(ROOT/'artifacts/pbs_six_closeout_20261201/resume_training.sh','six4685/original_resume_training.sh')
    export=ROOT/'artifacts/pbs_six_duel_20261201/source2580'
    for name in ('frames.bin','solver.pt','environment.pt','manifest.json','export_verified.json'):add(export/name,'six2580/'+name)
    rows=[];started=time.time()
    for src,rel in files:
        before=src.stat();sha=digest(src);after=src.stat()
        assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns),src
        rows.append(dict(path=rel,bytes=before.st_size,sha256=sha,source=src.relative_to(ROOT).as_posix()))
        (OUT/'staging_progress.json').write_text(json.dumps(dict(stage='hashing',files=len(rows),total_files=len(files),bytes=sum(x['bytes'] for x in rows),seconds=time.time()-started)))
    result=dict(source_instance=63415361,volume=63635990,files=rows,bytes=sum(x['bytes'] for x in rows),utc=time.time(),source_retirement_authorized=False)
    (DEST/'MANIFEST.json').write_text(json.dumps(result,indent=2))
    (DEST/'packages.txt').write_text(subprocess.check_output(['/venv/main/bin/python','-m','pip','freeze'],text=True))
    (DEST/'README.txt').write_text('S6 archive: 4685 full checkpoint plus 2580 playable-only. Both use original frozen 2x2 M.\nRestore verification and relocation instructions pending; do not retire sources based only on file copy.\n')
    (OUT/'staging_complete.json').write_text(json.dumps(dict(files=len(rows),bytes=result['bytes'],seconds=time.time()-started,manifest_sha256=digest(DEST/'MANIFEST.json')),indent=2))
    print((OUT/'staging_complete.json').read_text(),flush=True)
if __name__=='__main__':main()
