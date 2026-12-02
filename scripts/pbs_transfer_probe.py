"""Read-only compression and transfer diagnostics for the migration."""
import json,time
from pathlib import Path
import zstandard
from scripts.pbs_transfer_ranges import BASE,FRAME,SIZE

for offset in (0,SIZE//2,SIZE-64*2**20):
    with (BASE/FRAME).open('rb') as f:f.seek(offset);raw=f.read(64*2**20)
    start=time.perf_counter();packed=zstandard.ZstdCompressor(level=1).compress(raw)
    print(json.dumps(dict(offset=offset,raw=len(raw),compressed=len(packed),ratio=len(packed)/len(raw),seconds=time.perf_counter()-start)),flush=True)
