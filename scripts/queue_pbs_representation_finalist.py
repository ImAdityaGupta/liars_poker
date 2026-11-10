"""Finish the chosen representation's search and learning gates sequentially."""
import sys,time,subprocess,json
from pathlib import Path

root=Path('/root/liars_poker');out=root/'artifacts/pbs55_representation_screen_20261110'
candidate='warm_augmented_density_s101';model=str(out/f'{candidate}.pt')
while not (out/'validation_complete').exists():time.sleep(15)
commands=[
    [sys.executable,'scripts/check_pbs_representations.py','--device','cuda'],
    [sys.executable,'scripts/probe_pbs_representations.py','--model',model,
        '--out',str(out/f'{candidate}_tuning.json'),'--source-check'],
    [sys.executable,'scripts/smoke_pbs_representation_learning.py','--model',model],
    [sys.executable,'scripts/evaluate_pbs_representation_candidates.py','--models',model]]
for i,cmd in enumerate(commands):
    (out/'finalist_status.json').write_text(json.dumps(dict(stage=i,command=cmd)))
    with (out/'finalist.log').open('ab') as f:subprocess.run(cmd,cwd=root,stdout=f,stderr=f,check=True)
(out/'finalist_complete').write_text('Search tuning, fresh-label/fit/resume smoke and deployment check complete.\n')
