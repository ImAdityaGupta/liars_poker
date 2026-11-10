"""Compact read-only report for the convergence audit."""
from pathlib import Path
import json
root=Path('artifacts/pbs18_20261103')
for name in ('capacity_plain','capacity_rich','valid_ranges'):
    p=root/name
    if (p/'model.json').exists():
        m=json.loads((p/'model.json').read_text())
        print(json.dumps(dict(model=name,update=m['update'],seconds=m['seconds'],
            validation={k:v for k,v in m['validation'].items() if k!='by_last'},
            training={k:v for k,v in m['training'].items() if k!='by_last'})))
    for f in (p/'events.jsonl',p/'eval/events.jsonl'):
        if f.exists():
            for line in f.read_text().splitlines():
                row=json.loads(line)
                if 'mode' in row:print(json.dumps(dict(source=str(f),**row)))
for folder in sorted((root/'targeted').glob('round*')):
    for sub in ('eval','eval_depth4'):
        f=folder/sub/'events.jsonl'
        if f.exists():
            for line in f.read_text().splitlines():
                row=json.loads(line)
                if 'mode' in row:print(json.dumps(dict(source=str(f),**row)))
