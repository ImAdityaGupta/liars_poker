"""Restart only the known research dashboard; no training process control."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

root=Path(__file__).resolve().parents[1];os.chdir(root)
for proc in Path('/proc').iterdir():
    if not proc.name.isdigit():continue
    try:args=(proc/'cmdline').read_bytes().split(b'\0')
    except OSError:continue
    if any(a.endswith(b'/monitor_pbs_dense_data.py') for a in args):
        os.kill(int(proc.name),signal.SIGTERM)
time.sleep(1)
out=root/'artifacts/pbs_handoff_20261118';out.mkdir(parents=True,exist_ok=True)
with (out/'dashboard.log').open('a') as f:
    child=subprocess.Popen([sys.executable,'-u','scripts/monitor_pbs_dense_data.py',
        '--out','artifacts/pbs_dense_data_20261116'],stdout=f,stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,start_new_session=True)
print(child.pid)
