"""Read-only production timings from saved rho progress and block timestamps."""
import json,time
from pathlib import Path

root=Path('artifacts/cfr69_rho_meta_20261026')
state=json.loads((root/'status.json').read_text())
events=[json.loads(line) for line in (root/'events.jsonl').read_text().splitlines()]
out=dict(status=state,completed_stages=[e for e in events if e.get('status')=='complete'])
progress=json.loads(Path(state['progress']).read_text());out['progress']=progress
folder=Path(state['progress']).parent/'column'
if folder.exists():
    rows=sorted((p.stat().st_mtime,p.name) for p in folder.glob('b_*.json'))
    now=time.time();rates=[]
    for seconds in (300,900,1800):
        selected=[t for t,n in rows if t>=now-seconds]
        if len(selected)>1:
            rate=(len(selected)-1)*32/(max(selected)-min(selected))
            rates.append(dict(window_seconds=seconds,blocks=len(selected),histories_per_second=rate,
                remaining_hours_at_this_rate=(progress['total']-progress['completed'])/rate/3600))
    out.update(recent_rates=rates,last_block_age_seconds=now-rows[-1][0],
               current_stage_hours=(now-state['started'])/3600)
print(json.dumps(out,indent=2))
