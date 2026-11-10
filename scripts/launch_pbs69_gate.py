"""Launch serial tuning, correctness gates and overnight training in tmux."""
import subprocess
from pathlib import Path
root=Path('/root/liars_poker');out=root/'artifacts/pbs69_20261105';out.mkdir(exist_ok=True)
for name in ('pbs69_gate','pbs69_main','pbs30_recipe_screen'):
    assert subprocess.run(['tmux','has-session','-t','='+name],capture_output=True).returncode!=0,name
cmd='cd /root/liars_poker && /venv/main/bin/python -u scripts/tune_pbs69.py > artifacts/pbs69_20261105/tuning.log 2>&1 && bash scripts/start_pbs69.sh >> artifacts/pbs69_20261105/tuning.log 2>&1'
subprocess.run(['tmux','new-session','-d','-s','pbs69_gate',cmd],check=True)
print('Tuning gate launched; training follows only if correctness checks pass')
