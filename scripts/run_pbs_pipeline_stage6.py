"""Run a bounded runtime probe once the one-round learning pilot finishes."""
import json,os,subprocess,sys,time
from pathlib import Path
out=Path('artifacts/pbs55_pipeline_20261109');start=time.monotonic()
while subprocess.run(['tmux','has-session','-t','pbs55_pipeline_stage5'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0:
    if time.monotonic()-start>3600:raise RuntimeError('Pilot exceeded one hour; review before continuing')
    time.sleep(10)
if not json.loads((out/'stage5_status.json').read_text()).get('completed'):raise RuntimeError('Pilot failed')
env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
tasks=[['-m','pytest','tests/test_pbs_pipeline_research.py','tests/test_pbs_internal_targets.py','-q'],['scripts/pbs_sibling_mass_bench.py']]
for i,task in enumerate(tasks):
    with (out/f'stage6_{i+1}.log').open('a') as log:subprocess.run([sys.executable,*task],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
(out/'stage6_status.json').write_text(json.dumps(dict(completed=True,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))))
