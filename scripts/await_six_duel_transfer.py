"""VM-resident launch guard: transfer completion does not depend on the laptop."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

OUT=Path('/root/liars_poker/artifacts/pbs_six_duel_20261201')
SOURCE='/root/liars_poker/artifacts/pbs_six_closeout_20261201/source_checkpoint'
deadline=time.monotonic()+5400
while not (OUT/'parallel_verified.json').exists():
    if time.monotonic()>deadline:raise TimeoutError('Transfer not verified after90minutes; no scoring launched')
    time.sleep(10)
env=dict(os.environ,PBS_SIX_FRONTIER_OUT=str(OUT),PBS_SIX_FRONTIER_SOURCE=str(OUT/'source2580'),
         LD_LIBRARY_PATH='/usr/lib/x86_64-linux-gnu')
subprocess.run([sys.executable,'-m','scripts.launch_six_duel','--source',SOURCE],
               cwd=OUT/'runtime',env=env,check=True)
