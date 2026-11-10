import json,math
from pathlib import Path
rows=[json.loads(s) for s in Path('artifacts/pbs69_20261105/match_events.jsonl').read_text().splitlines()]
calls=[r for r in rows if r['kind']=='search' and 0<=r['last']<67]
actual=sum(r['rows'] for r in calls)
padded=sum(16*math.ceil(r['rows']/16) for r in calls)
weight=lambda r:max(0,67-r['last'])*max(0,66-r['last'])/2
print(json.dumps(dict(calls=len(calls),actual_rows=actual,numerical_rows=padded,
    nominal_occupancy=actual/padded,
    leaf_weighted_occupancy=sum(r['rows']*weight(r) for r in calls)/sum(16*math.ceil(r['rows']/16)*weight(r) for r in calls),
    singleton_calls=sum(r['rows']==1 for r in calls),
    singleton_seconds=sum(r['seconds'] for r in calls if r['rows']==1),
    total_search_seconds=sum(r['seconds'] for r in calls)),indent=2))
