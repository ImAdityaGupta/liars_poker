"""Bounded-memory verification of the downloaded full-size playable smoke."""
import hashlib
import json
from pathlib import Path
import tarfile
import zstandard as zstd


def digest(stream):
    h=hashlib.sha256()
    while block:=stream.read(8*2**20):h.update(block)
    return h.hexdigest()


if __name__=='__main__':
    path=Path('artifacts/pbs_uniform_six_20261129/full_size_playable_smoke.tar.zst')
    meta=json.loads(path.with_suffix('.zst.json').read_text())
    with path.open('rb') as f:assert digest(f)==meta['sha256']
    seen={};raw=0
    with path.open('rb') as f,zstd.ZstdDecompressor().stream_reader(f) as stream:
        with tarfile.open(fileobj=stream,mode='r|') as tar:
            for member in tar:
                assert member.isfile();seen[member.name]=digest(tar.extractfile(member));raw+=member.size
    assert seen==meta['files'];assert raw==meta['raw_bytes']
    result=dict(passed=True,sha256=meta['sha256'],files=len(seen),raw_bytes=raw,archive_bytes=path.stat().st_size)
    path.with_suffix('.verified.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
