import json,subprocess,sys,time
from pathlib import Path
out=Path('artifacts/pbs55_pipeline_20261109');start=time.monotonic()
while subprocess.run(['tmux','has-session','-t','pbs55_pipeline_stage6'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0:
    if time.monotonic()-start>3600:raise RuntimeError('Previous stage exceeded one hour')
    time.sleep(10)
if not json.loads((out/'stage6_status.json').read_text()).get('completed'):raise RuntimeError('Previous stage failed')
with (out/'stage7.log').open('a') as log:
    subprocess.run([sys.executable,'scripts/pbs_halfstep_probe.py'],stdout=log,stderr=subprocess.STDOUT,check=True)
(out/'stage7_status.json').write_text(json.dumps(dict(completed=True,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()))))
