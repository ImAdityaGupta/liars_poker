"""Preserve the failed telemetry launch receipt, stop its retries, then revalidate."""
import os
from pathlib import Path
import signal
from scripts.run_pbs_large_overnight import OUT,read
for file in ('owner.json','worker.json'):
    info=read(OUT/file)
    if not info:continue
    path=Path(f'/proc/{info["pid"]}/cmdline')
    if path.exists() and b'run_pbs_large_overnight' in path.read_bytes():
        os.kill(info['pid'],signal.SIGTERM)
        try:os.kill(info['pid'],signal.SIGCONT)
        except ProcessLookupError:pass
assert not (OUT/'checkpoint.pt.zst').exists()
assert not (OUT/'opening_4096/complete.json').exists()
(OUT/'manifest.json').rename(OUT/'manifest_before_telemetry_fix.json')
print('Stopped reporting-error retries; source checkpoint and all receipts retained.')
