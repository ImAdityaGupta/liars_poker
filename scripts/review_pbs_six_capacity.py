"""Read-only size and grouping report for a saved full-size run."""
import argparse
from collections import Counter
from math import comb
import json
from scripts.pbs_six_common import OUT,atomic
from scripts.pbs_upper_trace import UpperTrace
from scripts.pbs_stream_engine import partition_batches,uniform_counts


def main(a):
    folder=OUT/a.tag
    raw=json.loads((folder/'trace.json').read_text());identity=raw['identity']
    writer=UpperTrace(folder,identity);k=identity['claims'];h=identity['hands']
    plans=partition_batches(k,identity['target_nodes'],identity['max_batch'])
    groups=[];shapes=set()
    for g in writer.manifest.get('growth',[]):
        counts=Counter((x['plan'],x['last']) for x in g['expansions'])
        for (pi,last),count in counts.items():
            nodes,leaves,edges=uniform_counts(k-last-1,2)
            cap=min(128,max(1,200000//nodes))
            for start in range(0,count,cap):
                batch=min(cap,count-start);shapes.add((last,batch))
                groups.append(dict(plan=pi,last=last,batch=batch,edges=batch*sum(edges),leaves=batch*leaves))
    record_sizes=[x['bytes'] for x in raw['records']]
    early_bytes=sum(p['batch']*h*4*((k-p['second'])+(k-p['second']-1)*(k-p['second'])//2) for p in plans)
    target=identity['growth_stages']*identity['selection_updates']+raw.get('target_final_updates',identity['final_updates'])
    out=dict(tag=a.tag,updates=writer.count,parent_batches=len(plans),child_batches=len(groups),
        child_shapes=len(shapes),child_batch_histogram=dict(sorted(Counter(x['batch'] for x in groups).items())),
        extra_edges=sum(x['edges'] for x in groups),early_average_gib=early_bytes/2**30,
        child_raw_fixed12_gib=sum(h*(x['edges']+5*x['leaves'])*(1.5+4/256) for x in groups)/2**30,
        trace_mib=raw['committed_bytes']/2**20,
        trace_at_target_gib=(sum(record_sizes[-8:])/max(1,len(record_sizes[-8:])))*target/2**30,
        final_target_global_updates=target,
        largest_child_batch_count_per_parent=max(Counter(x['plan'] for x in groups).values(),default=0))
    atomic(folder/'capacity_review.json',out);print(json.dumps(out))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='full69_growth_stress_v1');main(p.parse_args())
