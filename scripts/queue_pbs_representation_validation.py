"""Run transfer checks and the frozen source reference after fitting finishes."""
import sys,time,subprocess
from pathlib import Path

root=Path('/root/liars_poker');out=root/'artifacts/pbs55_representation_screen_20261110'
while not (out/'all_screens_complete.json').exists():time.sleep(15)
commands=[
    [sys.executable,'scripts/check_pbs_representations.py','--device','cuda'],
    [sys.executable,'scripts/screen_pbs_representations.py','--seeds','101','202',
        '--candidates','warm_base,warm_structured,warm_scaled,warm_augmented_density'],
    [sys.executable,'scripts/audit_pbs_representation_transfer.py'],
    [sys.executable,'scripts/evaluate_pbs_representation_candidates.py','--models',
        'artifacts/pbs55_representation_source_20261110/checkpoint.pt']]
with (out/'validation.log').open('ab') as f:
    for cmd in commands:subprocess.run(cmd,cwd=root,stdout=f,stderr=f,check=True)
(out/'validation_complete').write_text('Numerical gates, later-B transfer checks and source B18 match completed.\n')
