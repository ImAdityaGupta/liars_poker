"""Check every transferred policy file against its archive extraction hash."""
import hashlib,json
from pathlib import Path
root=Path('/root/liars_poker');records=json.loads((root/'artifacts/opponents_manifest.json').read_text())
for row in records:
    p=root/row['path'];assert p.resolve().is_relative_to(root/'artifacts')
    h=hashlib.sha256()
    with p.open('rb') as f:
        while chunk:=f.read(2**20):h.update(chunk)
    assert p.stat().st_size==row['bytes'] and h.hexdigest()==row['sha256'],row['path']
suffix=next(r for r in records if r['path'].endswith('00013500i/average_policy/blobs.npz'))
assert suffix['sha256']=='acdea8e1324382e72be7837aed11ec0c5f675aecfe74df35b7f044ddf797cdba'
out=root/'artifacts/pbs69_20261105';out.mkdir(exist_ok=True)
(out/'opponents_verified.json').write_text(json.dumps(dict(verified=True,files=records),indent=2))
print('Verified all',len(records),'reference files and S13500 suffix identity')
