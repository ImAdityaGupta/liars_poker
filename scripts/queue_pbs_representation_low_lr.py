"""Brief LR check while the boundary screen is active; release A afterwards."""
import sys,time,fcntl,subprocess
from pathlib import Path
root=Path('/root/liars_poker');screen=root/'artifacts/pbs55_representation_screen_20261110'
with (root/'artifacts/pbs_dual_gpu.lock').open('a') as lock:
    # Never queue behind an indefinite learner: it does not release this lock
    # between rounds. A future use must begin at an already paused boundary.
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    deadline=time.monotonic()+600
    while not (screen/'conditional_complete').exists():
        if time.monotonic()>deadline:raise RuntimeError('Conditional screen did not finish; release learner lock')
        time.sleep(10)
    with (screen/'low_lr.log').open('ab') as f:
        subprocess.run([sys.executable,'scripts/screen_pbs_representations.py','--candidates',
            'warm_conditional_low,warm_augmented_density_low','--lr','1e-5','--seeds','101','202'],cwd=root,stdout=f,stderr=f,check=True)
        subprocess.run([sys.executable,'scripts/audit_pbs_representation_transfer.py'],cwd=root,stdout=f,stderr=f,check=True)
    (screen/'low_lr_complete').write_text('LR check and transfer audit complete; A learner lock released.\n')
