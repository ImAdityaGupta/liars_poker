"""Serialize the authorized H100 tests, never benchmark over another worker."""
import os
import subprocess
import sys
import time
from scripts.pbs_six_common import OUT

deadline=time.monotonic()+5400
while time.monotonic()<deadline:
    try:os.kill(1403,0)
    except ProcessLookupError:break
    time.sleep(15)
else:raise TimeoutError('Transport test still running; did not start compute benchmark')
if not (OUT/'h100_transport_v1'/'complete.json').exists():
    raise RuntimeError('Transport test failed; inspect before running compute sweep')
subprocess.run([sys.executable,'-u','-m','scripts.benchmark_pbs_h100_compute'],check=True)
