"""Small read-only report for the live production match benchmark."""
import json
from pathlib import Path
out=Path('artifacts/pbs69_20261105/match_benchmark')
events=[json.loads(s) for s in (out/'events.jsonl').read_text().splitlines()]
search=[r for r in events if r['kind']=='search']
print(json.dumps(dict(status=events[-1],completed_search_calls=len(search),
    solved_rows=sum(r['rows'] for r in search),search_seconds=sum(r['seconds'] for r in search),
    slowest=sorted(search,key=lambda r:r['seconds'],reverse=True)[:5],
    completed_seat_blocks=[r for r in events if r['kind']=='range_evaluation_progress']),indent=2))
for path in out.glob('B_*.json'):
    r=json.loads(path.read_text());result=r['result'];n=sum(s['games'] for s in result['seats'] if s)
    print(json.dumps(dict(file=str(path),result=result,trajectories_per_second=n/result['seconds'],
        search_fraction=r['search_seconds']/result['seconds'],
        projected_4096_per_seat_minutes=result['seconds']*8192/n/60,
        peak_allocated_gib=r['peak_allocated_gib'],peak_reserved_gib=r['peak_reserved_gib']),indent=2))
