"""Finite diagnostic queue; stops on failure and never restarts old training."""
import json,subprocess,sys,time
from pathlib import Path
out=Path('artifacts/pbs55_pipeline_20261109')
tasks=[
    ['scripts/pbs_pipeline_research.py','--mode','fit','--arms','warm_call,warm_all'],
    ['scripts/pbs_pipeline_eval.py','--mode','benchmark','--arms','baseline,cold_call,cold_all,cold_all_residual','--out','artifacts/pbs55_pipeline_20261109/padded_speed'],
    ['scripts/pbs_pipeline_eval.py','--mode','evaluate','--arms','cold_all_residual,warm_all','--pools','2','--out','artifacts/pbs55_pipeline_20261109/matches'],
]
for i,task in enumerate(tasks):
    event=dict(stage=i+1,total=len(tasks),command=task,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))
    (out/'queue_status.json').write_text(json.dumps(event))
    with (out/f'stage3_{i+1}.log').open('a') as log:
        subprocess.run([sys.executable,*task],stdout=log,stderr=subprocess.STDOUT,check=True)
(out/'queue_status.json').write_text(json.dumps(dict(completed=True,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))))
