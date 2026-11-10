"""Launch only the three newly requested short-search arms; reuse the rest."""
import subprocess
from pathlib import Path

root = Path('/root/liars_poker')
assert (root / 'artifacts/pbs55_weighted_overnight_20261107/PAUSE').exists()
session = 'pbs55_short_budget_round49'
assert subprocess.run(['tmux', 'has-session', '-t', session], capture_output=True).returncode != 0
if subprocess.run(['tmux', 'has-session', '-t', 'pbs55_monitor'], capture_output=True).returncode == 0:
    pane = subprocess.check_output(['tmux', 'list-panes', '-t', 'pbs55_monitor', '-F', '#{pane_start_command}'], text=True)
    assert 'monitor_pbs55_weighted.py' in pane, pane
    subprocess.run(['tmux', 'kill-session', '-t', 'pbs55_monitor'], check=True)
subprocess.run(['tmux', 'new-session', '-d', '-s', 'pbs55_monitor', '-c', str(root),
                '/venv/main/bin/python scripts/monitor_pbs55_weighted.py --out artifacts/pbs55_weighted_overnight_20261107 --port 18810'], check=True)
subprocess.run(['tmux', 'new-session', '-d', '-s', session, '-c', str(root),
                'bash scripts/start_pbs55_short_budget_comparison.sh'], check=True)
print('Short-budget comparison launched; training remains paused.', flush=True)
