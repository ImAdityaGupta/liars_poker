"""Launch the authorized comparison behind the existing safe pause request."""
import json
import subprocess
import sys
from pathlib import Path

root = Path('/root/liars_poker')
sys.path.insert(0, str(root))
parent = root / 'artifacts/pbs55_weighted_overnight_20261107'
assert (parent / 'PAUSE').exists()
assert (parent / 'round0049.pt').exists()
status = json.loads((parent / 'status.json').read_text())
print(json.dumps(dict(training_status=status['kind'], round=status['round'])), flush=True)
session = 'pbs55_search_budget_round49'
assert subprocess.run(['tmux', 'has-session', '-t', session], capture_output=True).returncode != 0
pending = dict(config=dict(round=49, budgets=[1024, 2048, 4096], games_per_seat=128),
               evaluations=[], paired=[], status=dict(kind='queued_after_training_save_and_smoke'))
from scripts.run_pbs30 import atomic_json
atomic_json(parent / 'search_budget_comparison.json', pending)
if subprocess.run(['tmux', 'has-session', '-t', 'pbs55_monitor'], capture_output=True).returncode == 0:
    pane = subprocess.check_output(['tmux', 'list-panes', '-t', 'pbs55_monitor', '-F', '#{pane_start_command}'], text=True)
    assert 'monitor_pbs55_weighted.py' in pane, pane
    subprocess.run(['tmux', 'kill-session', '-t', 'pbs55_monitor'], check=True)
subprocess.run(['tmux', 'new-session', '-d', '-s', 'pbs55_monitor', '-c', str(root),
                '/venv/main/bin/python scripts/monitor_pbs55_weighted.py --out artifacts/pbs55_weighted_overnight_20261107 --port 18810'], check=True)
subprocess.run(['tmux', 'new-session', '-d', '-s', session, '-c', str(root),
                'bash scripts/start_pbs55_search_budget_comparison.sh'], check=True)
print('Comparison queued; original hybrid VM untouched.', flush=True)
