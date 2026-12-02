"""CPU-only reconstruction of remaining recovery workload and timings."""
import json
from collections import Counter
from scripts.pbs_six_common import OUT,atomic
from scripts.pbs_upper_trace import UpperTrace
from scripts.pbs_stream_engine import partition_batches

folder=OUT/'production_uniform6_10m_v1'
w=UpperTrace(folder,json.loads((folder/'trace.json').read_text())['identity'])
plans=partition_batches(69,1200000,64)
counts=Counter();cost=Counter()
for g in w.manifest['growth']:
    for v in g['expansions']:
        counts[v['plan']]+=1
        n=68-v['last'];cost[v['plan']]+=(w.count-g['iteration'])*n*n
events=[]
for line in (folder/'worker.log').read_text(errors='replace').splitlines():
    try:r=json.loads(line)
    except ValueError:continue
    if r.get('stage') in ('state_recovery','partition_replay') and r.get('updates')==432:events.append(r)
rows=[dict(partition=i,last=p['second'],batch=p['batch'],nodes=p['batch']*p['nodes'],children=counts[i],child_work=cost[i]) for i,p in enumerate(plans)]
done=max((r['partition'] for r in events if r['stage']=='state_recovery'),default=0)
result=dict(done=done,total=len(plans),last_event=events[-1],remaining_children=sum(r['children'] for r in rows[done:]),
    total_children=sum(counts.values()),remaining_child_work=sum(r['child_work'] for r in rows[done:]),total_child_work=sum(cost.values()),
    remaining_parent_nodes=sum(r['nodes'] for r in rows[done:]),total_parent_nodes=sum(r['nodes'] for r in rows),rows=rows,
    recent_partition_completions=[r for r in events if r['stage']=='state_recovery'][-5:])
atomic(OUT/'recovery_work_audit.json',result)
print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
