"""Short conditional-feature screen at a saved boundary, then resume A."""
import sys,time,subprocess,fcntl,json
from pathlib import Path

root=Path('/root/liars_poker');screen=root/'artifacts/pbs55_representation_screen_20261110'
run=root/'artifacts/pbs55_representation_learning_20261110';pause=run/'PAUSE'
marker='Temporary boundary pause for conditional-opponent representation screen.\n'
with pause.open('x') as f:f.write(marker)
commands=[
    [sys.executable,'scripts/check_pbs_representations.py','--device','cuda'],
    [sys.executable,'scripts/screen_pbs_representations.py','--candidates','conditional_shared,warm_conditional','--seeds','101','202'],
    [sys.executable,'scripts/audit_pbs_representation_transfer.py']]
try:
    with (root/'artifacts/pbs_dual_gpu.lock').open('a') as lock:
        while True:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lock,fcntl.LOCK_UN);break
            except BlockingIOError:time.sleep(10)
    with (screen/'conditional_followup.log').open('ab') as f:
        for i,cmd in enumerate(commands):
            (screen/'conditional_status.json').write_text(json.dumps(dict(stage=i,command=cmd)))
            subprocess.run(cmd,cwd=root,stdout=f,stderr=f,check=True)
    (screen/'conditional_complete').write_text('Conditional-opponent feature screen and transfer checks complete.\n')
finally:
    # This helper only owns its own marker. Preserve any later user pause.
    if pause.exists() and pause.read_text()==marker:
        pause.unlink()
        subprocess.run(['tmux','new-session','-d','-s','pbs_repr_after_conditional',
            'cd /root/liars_poker && /venv/main/bin/python scripts/launch_pbs_representation_learning.py >> artifacts/pbs55_representation_learning_20261110/launcher.log 2>&1'],check=True)
