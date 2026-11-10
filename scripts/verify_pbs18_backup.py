"""Stream-verify the compact backup without loading policy tensors into RAM."""
import argparse,hashlib,json,tarfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('--sha256',required=True);a=p.parse_args()
path=Path(a.archive);h=hashlib.sha256()
with path.open('rb') as f:
    while chunk:=f.read(1024*1024):h.update(chunk)
assert h.hexdigest()==a.sha256,(h.hexdigest(),a.sha256)
with tarfile.open(path,'r:gz') as tar:
    manifest=json.load(tar.extractfile('report/bundle_manifest.json'))
    for entry in manifest:
        f=tar.extractfile(entry['path']);h=hashlib.sha256();size=0
        while chunk:=f.read(1024*1024):h.update(chunk);size+=len(chunk)
        assert size==entry['bytes'] and h.hexdigest()==entry['sha256'],entry['path']
print(json.dumps(dict(verified=True,files=len(manifest),archive=str(path),bytes=path.stat().st_size)))
