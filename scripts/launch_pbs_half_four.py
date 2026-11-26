"""Launch the finite authorized study and replace only its read-only dashboard."""
import fcntl,json,os,subprocess,sys,time
from pathlib import Path

root=Path('artifacts/pbs_half_four_20261116');root.mkdir(parents=True,exist_ok=True)
lock=Path('artifacts/pbs_dual_gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
for path in Path('/proc').glob('[0-9]*/cmdline'):
    try:args=path.read_bytes().split(b'\0')
    except OSError:continue
    if len(args)>2 and b'python' in args[0] and any(a.endswith((b'/monitor_pbs_call_teacher.py',b'/monitor_pbs_half_four.py')) for a in args[1:3]):
        os.kill(int(path.parent.name),15)
time.sleep(1)
with (root/'dashboard.log').open('a') as f:
    dashboard=subprocess.Popen([sys.executable,'-u','scripts/monitor_pbs_half_four.py'],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
with (root/'runner.log').open('a') as f:
    worker=subprocess.Popen([sys.executable,'-u','scripts/run_pbs_half_four.py'],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
(root/'launch.json').write_text(json.dumps(dict(worker=worker.pid,dashboard=dashboard.pid,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))))
print((root/'launch.json').read_text())
