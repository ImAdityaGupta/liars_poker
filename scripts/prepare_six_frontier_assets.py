"""Prepare only the frozen opponents needed by the December frontier study."""
from pathlib import Path
import json,tarfile,hashlib
import zstandard as zstd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/pbs_six_frontier_20261201'
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
    return h.hexdigest()
def main():
    OUT.mkdir(exist_ok=True)
    backup=ROOT/'artifacts/showdown55_references_20261129'
    manifest=json.loads((backup/'manifest.json').read_text())
    rows=[]
    for r in manifest['files']:
        if '/continuation_games_20261126/' in r['path']:
            p=backup/r['path'];assert p.stat().st_size==r['bytes'] and sha(p)==r['sha256']
            rows.append(dict(local=str(p),remote=r['path'],bytes=r['bytes'],sha256=r['sha256']))
    archive=ROOT/'artifacts/hybrid152k_backup_20261110/hybrid152k_20261110.tar.zst'
    with archive.open('rb') as src,zstd.ZstdDecompressor().stream_reader(src) as dec,tarfile.open(fileobj=dec,mode='r|') as tar:
        for member in tar:
            if not member.isfile() or '/average_policy/' not in member.name:continue
            suffix=member.name.split('/average_policy/',1)[1]
            p=OUT/'reference_hybrid152k/average_policy'/suffix
            assert p.resolve().is_relative_to((OUT/'reference_hybrid152k').resolve())
            p.parent.mkdir(parents=True,exist_ok=True)
            with tar.extractfile(member) as f,p.open('wb') as g:
                for b in iter(lambda:f.read(8*2**20),b''):g.write(b)
            rows.append(dict(local=str(p),remote='artifacts/reference_hybrid152k/average_policy/'+suffix,bytes=p.stat().st_size,sha256=sha(p)))
    assert any('/average_policy/' in r['remote'] for r in rows)
    (OUT/'asset_manifest.json').write_text(json.dumps(rows,indent=2))
    print(json.dumps(dict(files=len(rows),bytes=sum(r['bytes'] for r in rows))))
if __name__=='__main__':main()
