"""Durable finite follow-up: checkpoint resume, bounded retries, no VM changes."""
import argparse,json,subprocess,sys,time
from pathlib import Path

out=Path('artifacts/pbs55_call_features_20261109');out.mkdir(exist_ok=True)
parser=argparse.ArgumentParser()
parser.add_argument('--hours',type=float,default=6,help='Total active hours, including previous sessions.')
args=parser.parse_args()
command=[sys.executable,'scripts/run_pbs55_feature_learning.py',
    '--initial-model','artifacts/pbs55_pipeline_20261109/model_warm_all.pt','--hours',str(args.hours)]
for attempt in range(1,4):
    (out/'runner_status.json').write_text(json.dumps(dict(attempt=attempt,command=command,
        utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))))
    with (out/'runner.log').open('a') as log:
        result=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode==0:
        (out/'runner_status.json').write_text(json.dumps(dict(finished=True,attempt=attempt,
            note='Training, final evaluation, pause or disk guard exited cleanly; inspect status.json',
            utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))))
        break
    if attempt==3:raise RuntimeError('Three failed attempts; inspect runner.log; artifacts retained')
    time.sleep(60)
