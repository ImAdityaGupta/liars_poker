"""Small live status response without dumping per-hand fitting metrics."""
from pathlib import Path
import json,time
r=Path('artifacts/pbs18_20261103')
print(json.dumps(dict(utc=time.strftime('%Y-%m-%d %H:%M:%S',time.gmtime()))))
for f in sorted((r/'targeted_depth4').glob('round*/fit/events.jsonl')):
    rows=[json.loads(s) for s in f.read_text().splitlines()]
    print(json.dumps(dict(source=str(f),checkpoints=[{k:z[k] for k in ('update','exact_gap_percent','kind','best') if k in z} for z in rows])))
for name in ('targeted_depth4','verified_rich_depth6','sampled_rich_depth6','cfr_avg_depth2','cfr_avg_depth4','early_oracle_small','verified_rich_depth6_long'):
    f=r/name/'events.jsonl'
    if f.exists():
        rows=[json.loads(s) for s in f.read_text().splitlines()]
        print(json.dumps(dict(source=name,latest=[{k:v for k,v in z.items() if k not in ('metrics','scores','groups')} for z in rows[-3:]])))
