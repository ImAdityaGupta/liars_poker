"""Apply the authorized mu08+ update budget after a clean stage-boundary pause."""
import json,os,subprocess,time
from pathlib import Path
root=Path('/root/liars_poker/artifacts/cfr69_mu_meta_20261026')
state=json.loads((root/'status.json').read_text())
assert state['status']=='paused' and state['meta']==7, state
assert not Path(f"/proc/{state['pid']}").exists(), 'Previous runner still alive'
assert not (root/'solve_mu08/progress.json').exists(), 'Future solve already started'
change=dict(from_meta=8,updates=4000,microbatch_schedule='2x1000,3x3000',
    reason='User requested 4000 CFR+ updates for mu going forward; completed mu01–mu07 retained at 2000.',
    configured=time.time())
tmp=root/'solve_schedule.pending';tmp.write_text(json.dumps(change,indent=2));os.replace(tmp,root/'solve_schedule.json')
subprocess.run(['/venv/main/bin/python','scripts/check_cfr69_mu_schedule.py'],cwd='/root/liars_poker',check=True)
(root/'STOP_AFTER_STAGE').unlink()
subprocess.run(['tmux','kill-session','-t','=cfr69_mu_dashboard'],check=True)
subprocess.run(['bash','scripts/start_cfr69_mu.sh'],cwd='/root/liars_poker',check=True)
print(json.dumps(change))
