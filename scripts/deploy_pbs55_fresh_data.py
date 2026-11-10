"""Deploy only this authorized research job; the separate hybrid VM is untouched."""
import argparse
import json
import subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');a=p.parse_args()
root=Path('/root/liars_poker');out=root/'artifacts/pbs55_fresh_data_20261108';out.mkdir(exist_ok=True)
previous=json.loads((root/'artifacts/pbs55_refresh4_learning_20261107/status.json').read_text())
assert previous['kind']=='completed_3h'
session='pbs55_fresh_preflight' if a.preflight else 'pbs55_fresh_data'
assert subprocess.run(['tmux','has-session','-t',session],capture_output=True).returncode!=0
if not a.preflight:
    assert json.loads((out/'preflight.json').read_text())['passed']
    assert subprocess.run(['tmux','has-session','-t','pbs55_fresh_preflight'],capture_output=True).returncode!=0
if subprocess.run(['tmux','has-session','-t','pbs55_monitor'],capture_output=True).returncode==0:
    pane=subprocess.check_output(['tmux','list-panes','-t','pbs55_monitor','-F','#{pane_start_command}'],text=True)
    assert 'monitor_pbs55_' in pane,pane
    subprocess.run(['tmux','kill-session','-t','pbs55_monitor'],check=True)
subprocess.run(['tmux','new-session','-d','-s','pbs55_monitor','-c',str(root),
    '/venv/main/bin/python scripts/monitor_pbs55_fresh_data.py --out artifacts/pbs55_fresh_data_20261108 --port 18810'],check=True)
command=('/venv/main/bin/python -u scripts/run_pbs55_fresh_data.py --preflight-only '
         '>> artifacts/pbs55_fresh_data_20261108/preflight.log 2>&1') if a.preflight else 'bash scripts/start_pbs55_fresh_data.sh'
subprocess.run(['tmux','new-session','-d','-s',session,'-c',str(root),command],check=True)
print(json.dumps(dict(session=session,preflight=a.preflight,output=str(out))))
