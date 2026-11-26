"""Read-only compact status for the 14 November finite baseline studies."""
import json
from pathlib import Path

for name in ('pbs_call_precision_20261114','pbs_shallow_curriculum_20261114','pbs_prototype_baseline_20261114'):
    out=Path('artifacts')/name
    row={'study':name}
    for label,path in [('status',out/'status.json'),('fit',out/'fit/status.json')]:
        if path.exists():
            r=json.loads(path.read_text());row[label]={k:r[k] for k in ('kind','utc','arm','step','best_step','budget','last','completed','total','cohort_end','elapsed') if k in r}
    if (out/'failed.json').exists():row['failure']=json.loads((out/'failed.json').read_text())
    if (out/'results.json').exists():
        r=json.loads((out/'results.json').read_text())
        if name.startswith('pbs_call_'):
            row['completed_scores']={k:{'seats':[z['win_percent'] for z in v['seats']],'seconds':v['seconds']} for k,v in r.items()}
        else:row['results']=r.get('arms',r)
    print(json.dumps(row))
