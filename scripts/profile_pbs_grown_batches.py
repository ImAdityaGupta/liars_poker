"""Profile representative grown batches without a full host-state replay.

The saved selected topology is real; initialized local reaches/state are used
only for this throughput diagnostic, never for strength or publication.
"""
import argparse
import json
import time
import torch
from scripts.pbs_six_common import OUT,atomic,event
from scripts.run_pbs_continuation_policy import load
from scripts.pbs_streaming_opening import StreamingOpening
from scripts.pbs_upper_trace import UpperTrace


@torch.no_grad()
def main(a):
    d,t,c,net,_=load('game',512);torch.set_num_threads(8);x=d.new_full((1,len(d)),1/len(d))
    folder=OUT/a.tag;identity=json.loads((folder/'trace.json').read_text())['identity']
    writer=UpperTrace(folder,identity)
    stream=StreamingOpening(d,t,net,x,x,target_nodes=identity['target_nodes'],max_batch=identity['max_batch'],
                            precision='fixed12',algorithm='ANS',host_mode='slab',prefetch=True,raw_children=a.raw_children,
                            fast_storage=a.fast_storage,raw_child_limit=a.raw_limit)
    if a.split_growth:
        all_items=[v for g in writer.manifest['growth'] for v in g['expansions']]
        for i in range(a.split_growth):stream.grow(all_items[i::a.split_growth])
    else:
        for g in writer.manifest['growth']:stream.grow(g['expansions'])
    stream.overlay.batch_children=not a.no_batch_children
    stream.overlay.pad_children=not a.no_pad_children
    stream.overlay.bulk_support=a.bulk_support
    stream.overlay.fence_per_bundle=not a.parent_fence
    stream.overlay.fast_paths=a.fast_paths
    stream.overlay.coalesced_children=a.child_pages
    stream.overlay.graph_children=a.graph_children
    pi=max(stream.overlay.groups,key=lambda i:len(stream.overlay.groups[i]))
    plan=stream.plans[pi];e=stream.engine(plan)
    own=[d.new_ones(plan['batch'],len(d)) for _ in (0,1)];roots=[v*x for v in own]
    def cycle(it):
        for seat in (0,1):
            with torch.profiler.record_function('parent_load'):
                stream.store.load(pi,e)
            with torch.profiler.record_function('all_children'):
                stream.overlay.prepare(pi,e,seat,own,[x,x],it)
            with torch.profiler.record_function('parent_solve'):
                e.run_half(seat,roots,own,it)
            with torch.profiler.record_function('parent_save'):
                stream.store.save_half(pi,e,seat)
    for it in range(3):cycle(it)
    torch.cuda.synchronize();start=time.perf_counter()
    for it in range(3,8):cycle(it)
    torch.cuda.synchronize();seconds=(time.perf_counter()-start)/5
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
        for it in range(8,10):cycle(it)
    table=prof.key_averages().table(sort_by='self_cpu_time_total',row_limit=35)
    name='grown_batch_profile_raw' if a.raw_children else 'grown_batch_profile'
    if a.split_growth:name+=f'_stages{a.split_growth}'
    if a.no_batch_children:name+='_unbatched'
    name+='_unbucketed' if a.no_pad_children else '_bucketed'
    if a.bulk_support:name+='_bulk'
    if a.parent_fence:name+='_parentfence'
    if a.fast_storage:name+='_faststorage'
    if a.fast_paths:name+='_paths'
    if a.child_pages:name+='_pages'
    if a.graph_children:name+='_graph'
    if a.raw_limit!=1048576:name+=f'_rawlimit{a.raw_limit}'
    (OUT/f'{name}.txt').write_text(table)
    out=dict(partition=pi,second=plan['second'],batch=plan['batch'],child_batches=len(stream.overlay.groups[pi]),
        groups_total=sum(map(len,stream.overlay.groups.values())),seconds=seconds,
        gpu_allocated_gib=torch.cuda.memory_allocated()/2**30,profile=table,raw_children=a.raw_children,
        state_gib=stream.store.bytes/2**30,split_growth=a.split_growth,batch_children=not a.no_batch_children,
        pad_children=not a.no_pad_children,child_graph_shapes=len(stream.overlay.engines))
    out.update(bulk_support=a.bulk_support,parent_fence=a.parent_fence)
    out.update(raw_limit=a.raw_limit,fast_storage=a.fast_storage,fast_paths=a.fast_paths,
        all_child_raw_upper_gib=sum(g['batch']*(sum(g['edges'])+5*g['leaves'])*len(d)*1.516
            for groups in stream.overlay.groups.values() for g in groups)/2**30)
    if stream.overlay.child_pages is not None:
        b=stream.overlay.child_pages
        out.update(page_hits=b.hits,page_fallbacks=b.fallbacks,page_rebuilds=b.rebuilds)
    atomic(OUT/f'{name}.json',out);event(stage='grown_batch_profile',**{k:v for k,v in out.items() if k!='profile'})
    print(table)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='full69_growth_stress_v1')
    p.add_argument('--raw-children',action='store_true')
    p.add_argument('--split-growth',type=int,default=0)
    p.add_argument('--no-batch-children',action='store_true');p.add_argument('--no-pad-children',action='store_true')
    p.add_argument('--bulk-support',action='store_true');p.add_argument('--parent-fence',action='store_true')
    p.add_argument('--raw-limit',type=int,default=1048576);p.add_argument('--fast-storage',action='store_true')
    p.add_argument('--fast-paths',action='store_true');p.add_argument('--child-pages',action='store_true')
    p.add_argument('--graph-children',action='store_true');main(p.parse_args())
