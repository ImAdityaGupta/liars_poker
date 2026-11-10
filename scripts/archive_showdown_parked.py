"""Stream only the four agreed parked games into a compact laptop backup."""
import json
from pathlib import Path
import subprocess
import tarfile
import time
from archive_showdown_migration import sha

ROOT=Path('/root/liars_poker')
QUEUE=ROOT/'artifacts/showdown_rank6_rotation_20261028'
OUT=ROOT/'archive_receipts/showdown_parked_20261030'

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    runs=[ROOT/'artifacts/showdown_rank6_2v2_2m_20261028']
    runs += [QUEUE/n for n in ('2v3-hybrid','3v2','4v2-hybrid')]
    active=json.loads((QUEUE/'active_allocations.json').read_text())['allocations']
    assert not set(active)&{r.name for r in runs}
    paths=set()
    for run in runs:
        checkpoint=run/'latest_checkpoint.pt.zst'
        assert checkpoint.exists()
        paths.add(checkpoint)
        q=run/'action_value_model.pt'
        if q.exists(): paths.add(q)
        snapshots=sorted(p.parent for p in (run/'snapshots').glob('*/READY.json'))
        assert snapshots
        paths.update(p for p in snapshots[-1].rglob('*') if p.is_file())
        paths.update(p for p in run.rglob('*') if p.is_file() and not p.is_symlink()
                     and p.suffix in ('.json','.jsonl','.log'))
    for folder in ('liars_poker','scripts','configs','tests'):
        paths.update(p for p in (ROOT/folder).rglob('*') if p.is_file()
                     and p.suffix in ('.py','.json','.sh'))
    paths.update(p for p in ROOT.iterdir() if p.is_file() and p.suffix in ('.toml','.txt','.md'))
    manifest=[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(paths)]
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    archive=OUT/'showdown_parked.tar.zst'
    assert not archive.exists(), 'Inspect existing archive before replacing'
    with archive.open('xb') as f:
        proc=subprocess.Popen(['zstd','-q','-3','-T2','-c'],stdin=subprocess.PIPE,stdout=f)
        try:
            with tarfile.open(fileobj=proc.stdin,mode='w|') as tar:
                for path in sorted(paths):tar.add(path,arcname=str(path.relative_to(ROOT)),recursive=False)
                tar.add(OUT/'manifest.json',arcname='backup_manifest.json')
        finally:proc.stdin.close()
        assert proc.wait()==0
    result=dict(archive=str(archive),bytes=archive.stat().st_size,sha256=sha(archive),
                files=len(paths),input_bytes=sum(x['bytes'] for x in manifest),completed_unix=time.time())
    temp=OUT/'result.tmp';temp.write_text(json.dumps(result,indent=2));temp.replace(OUT/'result.json')
    print(json.dumps(result),flush=True)

if __name__=='__main__':main()
