"""Finite follow-up, with per-stage logs, timeouts, and no training resume."""
import json,subprocess,sys,time
from pathlib import Path

out=Path('artifacts/pbs_numerical_review_20261114/final_v2');out.mkdir(parents=True,exist_ok=True)
jobs=[('long_double', ['scripts/probe_pbs_call_split.py','--out',str(out/'call_split_512.json'),
    '--updates','512','--cases','float64_split']),
    ('terminal_vs_neural',['scripts/benchmark_pbs_terminal_vs_neural.py','--out',str(out/'terminal_vs_neural.json')])]
status=dict(start=time.time(),stage='starting',completed=[])
for name,args in jobs:
    status['stage']=name;(out/'followup_status.json').write_text(json.dumps(status,indent=2))
    with (out/(name+'.log')).open('w') as log:
        try:result=subprocess.run([sys.executable,'-u',*args],stdout=log,stderr=subprocess.STDOUT,timeout=480)
        except subprocess.TimeoutExpired:
            status['stage']='timeout';status['failed']=name;break
    status['completed'].append(dict(name=name,exit_code=result.returncode))
    if result.returncode:
        status['stage']='failed';break
else:status['stage']='complete'
status['finish']=time.time();(out/'followup_status.json').write_text(json.dumps(status,indent=2))
