"""Small read-only summary; no CUDA imports or credentials."""
import json
from pathlib import Path
p=Path('artifacts/pbs55_learning_20261107')
for name in ('pilot_status.json','pilot_summary.json','final_gate.json','early_teachers.json'):
    path=p/name
    if not path.exists():continue
    r=json.loads(path.read_text())
    if name=='pilot_status.json':r={k:r[k] for k in ('kind','utc','last','completed','total') if k in r}
    if name=='pilot_summary.json':r=dict(passed=r['passed'],selected=r['selected']['name'],first_improvement=r['selected']['relative_improvement'],second_improvement=r['second_fit']['relative_improvement'])
    if name=='final_gate.json':r={k:r[k] for k in ('elapsed_speedup','throughput_speedup','range_audit','evaluations','passed')}
    print(json.dumps(dict(file=name,data=r)))
for updates in (1024,2048):
    path=p/f'gate_eval_{updates}.json'
    if path.exists():
        r=json.loads(path.read_text());print(json.dumps(dict(gate_updates=updates,seconds=r['seconds'],seats=r['seats'])))
out=Path('artifacts/pbs55_weighted_overnight_20261107')
if (out/'status.json').exists():print((out/'status.json').read_text())
