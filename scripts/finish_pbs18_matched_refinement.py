"""Stop this audit's diminishing-return refinement at a completed round boundary."""
import json,os,signal,time
from pathlib import Path
r=Path('artifacts/pbs18_20261103/targeted_depth4');pid=11814
deadline=time.monotonic()+300
while not (r/'round02/summary.json').exists():
    if time.monotonic()>deadline:raise TimeoutError('Round02 did not finish; no process stopped')
    time.sleep(2)
events=[json.loads(s) for s in (r/'round02/fit/events.jsonl').read_text().splitlines()]
initial=next(z['exact_gap_percent'] for z in events if z.get('kind')=='incumbent')
best=min(z['exact_gap_percent'] for z in events if 'exact_gap_percent' in z)
if best<initial-1e-4:raise RuntimeError('Round improved; leave remaining rounds running')
cmd=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
if 'scripts/refine_pbs18_search_values.py' not in cmd or 'targeted_depth4' not in cmd:
    raise RuntimeError('Unexpected process; no stop sent')
os.kill(pid,signal.SIGTERM)
row=dict(kind='stopped_after_round',round=2,time=time.time(),best_gap_percent=best,
         reason='No improvement in round02; preserve incumbent and proceed to solver/depth validation.')
(r/'stop_decision.json').write_text(json.dumps(row,indent=2))
with (r/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
(r/'status.json').write_text(json.dumps(row,indent=2));print(json.dumps(row),flush=True)
