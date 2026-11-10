"""Verify then publish common inputs atomically, with ready marker last."""
import hashlib,json,shutil,tarfile,io
from pathlib import Path
import zstandard as zstd
folder=Path('/root/liars_poker/artifacts/pbs55_seat_common_20261110');path=folder/'incoming/common.tar.zst'
h=hashlib.sha256()
with path.open('rb') as f:
    while b:=f.read(2**20):h.update(b)
assert h.hexdigest()=='bf3ea9ee21f14343ef567cd7c3ad7986b2a27d4c5f343a33308fabd5ceb35ece'
seen=set();ready=None
with path.open('rb') as f,zstd.ZstdDecompressor().stream_reader(f) as s,tarfile.open(fileobj=s,mode='r|') as tar:
    for member in tar:
        assert member.isfile() and member.name in ('initial.pt','ready.json','coefficients.json')
        assert member.name not in seen;seen.add(member.name)
        source=tar.extractfile(member)
        if member.name=='ready.json':ready=source.read()
        else:
            target=folder/member.name;tmp=folder/(member.name+'.tmp')
            with tmp.open('wb') as dest:shutil.copyfileobj(source,dest,2**20)
            tmp.replace(target)
assert len(seen)==3 and ready is not None
(folder/'ready.json').write_bytes(ready)
(folder/'transfer_verified.json').write_text(json.dumps(dict(verified=True,sha256=h.hexdigest(),files=sorted(seen))))
print('Verified common initialization published; GPU A may begin.')
