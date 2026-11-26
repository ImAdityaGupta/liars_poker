"""Launch the authorized queue and replace only the obsolete dashboard."""
import json,os,signal,subprocess,sys,time
from pathlib import Path
os.chdir(Path(__file__).resolve().parents[1])
out=Path('artifacts/pbs_current_half_20261116');out.mkdir(parents=True,exist_ok=True)
for p in Path('/proc').iterdir():
    if not p.name.isdigit():continue
    try:args=(p/'cmdline').read_bytes().split(b'\0')
    except (FileNotFoundError,PermissionError):continue
    if any(a.endswith(b'/queue_pbs_current_half_night.py') for a in args):raise RuntimeError('Queue already running')
    if any(a.endswith(b'/monitor_pbs_half_four.py') or a.endswith(b'/monitor_pbs_current_half.py') for a in args):
        os.kill(int(p.name),signal.SIGTERM)
time.sleep(1)
with (out/'dashboard.log').open('a') as f:
    dash=subprocess.Popen([sys.executable,'-u','scripts/monitor_pbs_current_half.py'],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
with (out/'queue.log').open('a') as f:
    queue=subprocess.Popen([sys.executable,'-u','scripts/queue_pbs_current_half_night.py','--out',str(out)],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
time.sleep(1);assert dash.poll() is None and queue.poll() is None
record=dict(queue_pid=queue.pid,dashboard_pid=dash.pid,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
(out/'launch.json').write_text(json.dumps(record,indent=2));print(json.dumps(record))
