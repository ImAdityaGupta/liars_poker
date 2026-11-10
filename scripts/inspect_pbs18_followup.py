"""Compact read-only status; no large tensors or credentials."""
import json
from pathlib import Path

base=Path('/root/liars_poker/artifacts/pbs18_20261103')
for name in ('deployment_comparison','bootstrap_depth4'):
    folder=base/name
    summary=folder/'summary.json'
    if summary.exists():
        rows=json.loads(summary.read_text())
        print(json.dumps({'run':name,'scores':[{k:r[k] for k in ('tag','round','gap_percent','p1_win','p2_win','seconds','selected_model') if k in r} for r in rows]}))
    events=folder/'events.jsonl'
    if events.exists():
        lines=events.read_text().splitlines()
        print(json.dumps({'run':name,'latest':json.loads(lines[-1])}))
diagnosis=base/'deployment_comparison/diagnosis/results.json'
if diagnosis.exists():print(json.dumps({'diagnosis':json.loads(diagnosis.read_text())}))
for name in ('deployment_comparison.log','bootstrap_followup.log'):
    path=base/name
    if path.exists():
        tail=path.read_text().splitlines()[-3:]
        print(json.dumps({'log':name,'tail':tail}))
