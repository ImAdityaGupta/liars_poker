"""Wait for paired matches, then run only bounded independent diagnostics."""
import json,subprocess,sys,time
from pathlib import Path
out=Path('artifacts/pbs55_pipeline_20261109')
start=time.monotonic()
while subprocess.run(['tmux','has-session','-t','pbs55_pipeline_stage3'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0:
    if time.monotonic()-start>5400:raise RuntimeError('Stage3 did not finish within 90 minutes')
    time.sleep(10)
if not json.loads((out/'queue_status.json').read_text()).get('completed'):
    raise RuntimeError('Stage3 failed: inspect its logs before continuing')
tasks=[['scripts/pbs_pipeline_fresh_score.py'],['scripts/pbs_internal_target_probe.py'],['scripts/pbs_pipeline_tune.py'],['scripts/pbs_average_query_probe.py']]
for i,task in enumerate(tasks):
    (out/'stage4_status.json').write_text(json.dumps(dict(stage=i+1,total=len(tasks),command=task,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))))
    with (out/f'stage4_{i+1}.log').open('a') as log:
        subprocess.run([sys.executable,*task],stdout=log,stderr=subprocess.STDOUT,check=True)
(out/'stage4_status.json').write_text(json.dumps(dict(completed=True,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))))
