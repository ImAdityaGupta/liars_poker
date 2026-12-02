"""Back up compact scores, provenance and resume instructions; no large tensors."""
import hashlib
import os
import tarfile
from pathlib import Path
from scripts.pbs_six_frontier_study import OUT, atomic


def main():
    paths=[]
    for folder,dirs,files in os.walk(OUT):
        dirs[:]=[v for v in dirs if v not in {'source_checkpoint','runtime','plan_cache','__pycache__'}]
        for name in files:
            path=Path(folder)/name
            if path.suffix in ('.json','.jsonl','.log','.sh') and path.stat().st_size<20*2**20:
                paths.append(path)
    archive=OUT/'reports.tar.gz';tmp=OUT/'reports.tar.gz.tmp'
    rows=[]
    with tarfile.open(tmp,'w:gz') as tar:
        for path in sorted(paths):
            relative=path.relative_to(OUT).as_posix()
            data=path.read_bytes();rows.append(dict(path=relative,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
            tar.add(path,arcname=relative)
    tmp.replace(archive)
    with archive.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    receipt=dict(bytes=archive.stat().st_size,sha256=sha,files=rows,
                 excludes='Large checkpoint, opponent policies, prefix tensors and later-plan caches remain on retained disk')
    atomic(OUT/'reports_receipt.json',receipt)
    print(__import__('json').dumps(receipt))


if __name__=='__main__':main()
