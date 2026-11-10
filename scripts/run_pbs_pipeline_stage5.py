"""Bounded average-belief probe and one learning round, after tuning completes."""
import json,subprocess,sys,time
from pathlib import Path
out=Path('artifacts/pbs55_pipeline_20261109')
start=time.monotonic()
while subprocess.run(['tmux','has-session','-t','pbs55_pipeline_stage4'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0:
    if time.monotonic()-start>1800:raise RuntimeError('Tuning did not finish within30 minutes')
    time.sleep(10)
if not json.loads((out/'stage4_status.json').read_text()).get('completed'):
    raise RuntimeError('Stage4 failed; inspect logs')
tasks=[['scripts/pbs_average_query_probe.py'],
       ['scripts/run_pbs55_feature_learning.py','--initial-model',str(out/'model_warm_all.pt'),'--hours','6','--pilot-rounds','1']]
for i,task in enumerate(tasks):
    (out/'stage5_status.json').write_text(json.dumps(dict(stage=i+1,total=len(tasks),command=task,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))))
    with (out/f'stage5_{i+1}.log').open('a') as log:
        subprocess.run([sys.executable,*task],stdout=log,stderr=subprocess.STDOUT,check=True)
(out/'stage5_status.json').write_text(json.dumps(dict(completed=True,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))))
