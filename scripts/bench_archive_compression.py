"""Small read-only compression probe on immutable archive ranges."""
import json,time
from pathlib import Path
import zstandard
p=Path('/root/liars_poker/artifacts/s6_storage_20261202/payload/six4685/checkpoint/frames.bin')
for offset in (40*2**30,100*2**30,170*2**30):
    with p.open('rb') as f:f.seek(offset);raw=f.read(64*2**20)
    rows=[]
    for level in (1,3,6):
        start=time.monotonic();out=zstandard.ZstdCompressor(level=level).compress(raw)
        rows.append({'level':level,'bytes':len(out),'seconds':time.monotonic()-start})
    print(json.dumps({'offset':offset,'raw':len(raw),'results':rows}),flush=True)
