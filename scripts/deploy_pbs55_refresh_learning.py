"""Launch the authorized finite learning branch; restart only its monitor."""
import json
import subprocess
from pathlib import Path
root = Path('/root/liars_poker')
parent = root/'artifacts/pbs55_weighted_overnight_20261107'
assert (parent/'PAUSE').exists()
assert json.loads((parent/'status.json').read_text())['kind'] == 'paused'
assert json.loads((root/'artifacts/pbs55_leaf_refresh_round49_20261107/status.json').read_text())['kind'] == 'leaf_refresh_complete_training_paused'
session = 'pbs55_refresh4_learning'
assert subprocess.run(['tmux','has-session','-t',session], capture_output=True).returncode != 0
if subprocess.run(['tmux','has-session','-t','pbs55_monitor'], capture_output=True).returncode == 0:
    pane = subprocess.check_output(['tmux','list-panes','-t','pbs55_monitor','-F','#{pane_start_command}'], text=True)
    assert 'monitor_pbs55_weighted.py' in pane, pane
    subprocess.run(['tmux','kill-session','-t','pbs55_monitor'], check=True)
subprocess.run(['tmux','new-session','-d','-s','pbs55_monitor','-c',str(root),
    '/venv/main/bin/python scripts/monitor_pbs55_weighted.py --out artifacts/pbs55_refresh4_learning_20261107 --port 18810'], check=True)
subprocess.run(['tmux','new-session','-d','-s',session,'-c',str(root),
    'bash scripts/start_pbs55_refresh_learning.sh'], check=True)
print('Refresh4 learning gates and three-hour self-play branch launched.')
