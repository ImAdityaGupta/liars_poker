"""Replace only this experiment's dashboard, leaving the GPU worker alone."""
import json,os,signal,subprocess,sys,time
from pathlib import Path
root=Path('artifacts/pbs_gsg_20261118')
receipt=root/'launch_receipt.json';data=json.loads(receipt.read_text());pid=data['dashboard_pid']
cmd=Path(f'/proc/{pid}/cmdline')
if cmd.exists():
    assert b'monitor_pbs_gsg.py' in cmd.read_bytes()
    os.kill(pid,signal.SIGTERM);time.sleep(1)
with (root/'dashboard.log').open('a') as f:
    child=subprocess.Popen([sys.executable,'scripts/monitor_pbs_gsg.py','--port','18810'],
        stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
data['dashboard_pid']=child.pid;receipt.write_text(json.dumps(data,indent=2));print(child.pid)
