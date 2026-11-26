"""Restart only this experiment's read-only dashboard."""
import os,signal,subprocess,sys,time
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
for p in Path('/proc').iterdir():
    if not p.name.isdigit():continue
    try:args=(p/'cmdline').read_bytes().split(b'\0')
    except (FileNotFoundError,PermissionError):continue
    if any(a.endswith(b'/monitor_pbs_current_half.py') for a in args):os.kill(int(p.name),signal.SIGTERM)
time.sleep(1)
with Path('artifacts/pbs_current_half_20261116/dashboard.log').open('a') as f:
    p=subprocess.Popen([sys.executable,'-u','scripts/monitor_pbs_current_half.py'],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
time.sleep(1);assert p.poll() is None;print(p.pid)
