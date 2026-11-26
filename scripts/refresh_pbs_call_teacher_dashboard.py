"""Restart only this study's read-only dashboard after a UI update."""
import os,subprocess,sys,time,json
from pathlib import Path
root=Path('artifacts/pbs_call_teacher_20261115')
for path in Path('/proc').glob('[0-9]*/cmdline'):
    try:args=path.read_bytes().split(b'\0')
    except OSError:continue
    if len(args)>2 and b'python' in args[0] and any(a.endswith(b'/monitor_pbs_call_teacher.py') for a in args[1:3]):
        os.kill(int(path.parent.name),15)
time.sleep(1)
with (root/'dashboard.log').open('a') as f:
    child=subprocess.Popen([sys.executable,'-u','scripts/monitor_pbs_call_teacher.py'],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
print(json.dumps(dict(pid=child.pid,port=18810)))
