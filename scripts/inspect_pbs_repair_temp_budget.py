"""Count decompressed checkpoint bytes without writing or loading tensors."""
import json
import shutil
from pathlib import Path
import zstandard as zstd

folder=Path('artifacts/pbs_repair_20261120')
path=folder/'learned_gsg_o4096_m2048_v2/opening_resume.pt.zst'
free=shutil.disk_usage(folder).free
size=0;complete=False
with path.open('rb') as raw,zstd.ZstdDecompressor().stream_reader(raw) as stream:
    while size<=free+(64<<20):
        data=stream.read(32<<20)
        if not data:complete=True;break
        size+=len(data)
result=dict(checkpoint_compressed_gib=path.stat().st_size/2**30,
            decompressed_gib=size/2**30,full_size_measured=complete,
            disk_free_gib=free/2**30,exceeds_disk_free=size>free,
            shm_free_gib=shutil.disk_usage('/dev/shm').free/2**30)
(folder/'memory_plan/temp_budget.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
