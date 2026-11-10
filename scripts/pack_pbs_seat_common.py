"""Small lossless initialization bundle for the second GPU."""
import hashlib,json,tarfile
from pathlib import Path
import zstandard as zstd
root=Path('/root/liars_poker');folder=root/'artifacts/pbs55_seat_common_20261110'
files=[folder/'initial.pt',folder/'ready.json',root/'artifacts/pbs55_leaf_refresh_round49_20261107/config.json']
archive=folder/'common.tar.zst'
with archive.open('wb') as f,zstd.ZstdCompressor(level=1,threads=2).stream_writer(f) as s:
    with tarfile.open(fileobj=s,mode='w|') as tar:
        for path in files:tar.add(path,arcname=path.name if path.name!='config.json' else 'coefficients.json')
h=hashlib.sha256()
with archive.open('rb') as f:
    while b:=f.read(2**20):h.update(b)
(folder/'common_receipt.json').write_text(json.dumps(dict(bytes=archive.stat().st_size,sha256=h.hexdigest())))
(folder/'coefficients.json').write_bytes(files[-1].read_bytes())
print((folder/'common_receipt.json').read_text())
