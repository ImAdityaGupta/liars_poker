"""Replace only the explicitly named old dashboard, never a compute worker."""
import argparse,json,os,signal,subprocess,sys,time,urllib.request
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('--replace-pid',type=int);a=p.parse_args()
out=Path('artifacts/pbs_half_learning_20261115');out.mkdir(parents=True,exist_ok=True)
if a.replace_pid:
    path=Path(f'/proc/{a.replace_pid}/cmdline')
    if path.exists():
        cmd=path.read_bytes().replace(b'\0',b' ').decode()
        assert 'monitor_pbs_depth_learning.py' in cmd and '--port 18810' in cmd,cmd
        os.kill(a.replace_pid,signal.SIGTERM);time.sleep(1)
with (out/'dashboard.log').open('a') as f:
    child=subprocess.Popen([sys.executable,'-u','scripts/monitor_pbs_baseline_learning.py'],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
(out/'dashboard_pid.json').write_text(json.dumps(dict(pid=child.pid)))
for _ in range(30):
    if child.poll() is not None:raise RuntimeError('Dashboard exited; inspect dashboard.log')
    try:
        with urllib.request.urlopen('http://127.0.0.1:18810/api/state',timeout=5) as r:
            state=json.load(r)
        print(json.dumps(dict(pid=child.pid,healthy=True,stage=(state.get('supervisor') or {}).get('kind'))));break
    except OSError:time.sleep(1)
else:raise RuntimeError('Dashboard did not start')
