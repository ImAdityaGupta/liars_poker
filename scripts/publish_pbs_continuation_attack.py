"""Reload the read-only 18813 publisher, leaving GPU workers untouched."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
from scripts.control_pbs_leaf_study import identity,atomic
OUT=ROOT/'artifacts/pbs_sog_learning_lab_20261121/five_search_20261124/continuation_attack'
OUT.mkdir(parents=True,exist_ok=True)
for path in Path('/proc').iterdir():
    if not path.name.isdigit():continue
    try:r=identity(int(path.name))
    except (OSError,ValueError,IndexError):continue
    cmd=r['command']
    if any(v.endswith('/monitor_pbs_sog_matrix.py') or v=='scripts/monitor_pbs_sog_matrix.py' for v in cmd) and '--port' in cmd and cmd[cmd.index('--port')+1]=='18813':
        os.kill(r['pid'],signal.SIGTERM)
time.sleep(1)
with (OUT/'dashboard.log').open('a') as f:
    p=subprocess.Popen([sys.executable,'-u','scripts/monitor_pbs_sog_matrix.py','--port','18813'],
        stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
for attempt in range(20):
    try:
        with urllib.request.urlopen('http://127.0.0.1:18813/api/state',timeout=5) as response:r=json.load(response)
        assert 'continuation_attack' in r['five']
        atomic(OUT/'dashboard.json',dict(pid=p.pid,port=18813));print('18813 ready; continuation attacker panel present');break
    except Exception:time.sleep(.5)
else:raise RuntimeError('Publisher did not return the new payload')
