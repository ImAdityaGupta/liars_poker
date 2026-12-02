"""Small read-only summary of the speed probes."""
import json
from scripts.pbs_six_common import OUT

rows=[]
for p in sorted(OUT.glob('prefetch_benchmark_*.json')):
    r=json.loads(p.read_text())
    if 'split12' not in r:continue
    rows.append(dict(second=r['second'],batch=r['batch'],leaf_rows=r['leaf_rows'],split=r['split12'],reuse=r['reuse_output'],
        seconds=r['median_seconds'].get('True'),state_gib=r['rows'][-1]['state_gib'],gpu_gib=r['rows'][-1]['gpu_allocated_gib']))
print(json.dumps(dict(cycles=rows),indent=2))
for name in ('speed_probe_queue.json','speed_storage_exact.json','child_batching_fast.json'):
    p=OUT/name
    if p.exists():print(name,p.read_text())
