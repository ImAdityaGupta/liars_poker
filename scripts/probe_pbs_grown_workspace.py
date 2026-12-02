"""Isolate grown-tree VRAM without reconstructing 120 GiB of host regrets."""
import argparse
import gc
import json
import time
import torch
from scripts.pbs_six_common import OUT,atomic,event
from scripts.run_pbs_continuation_policy import load
from scripts.pbs_streaming_opening import StreamingOpening
from scripts.pbs_upper_trace import UpperTrace


@torch.no_grad()
def main(a):
    torch.set_num_threads(8);d,t,c,net,_=load('game',512);x=d.new_full((1,len(d)),1/len(d))
    path=OUT/'full69_growth_stress_v1';identity=json.loads((path/'trace.json').read_text())['identity']
    writer=UpperTrace(path,identity);items=writer.manifest['growth'][0]['expansions']
    stream=StreamingOpening(d,t,net,x,x,target_nodes=1200000,max_batch=64,
                            precision='fixed12',algorithm='ANS',host_mode='slab',prefetch=True)
    stream.grow(items);rows=[]
    def report(stage,**extra):
        torch.cuda.synchronize()
        codec=stream.codec
        sizes=dict(parent_arena=stream.arena.bytes,child_arena=stream.overlay.arena.bytes,
            codec_buffers=sum(z.numel()*z.element_size() for pair in codec.buffers.values() for z in pair),
            codec_load=0 if codec.load_gpu is None else codec.load_gpu.numel(),
            prefetch=sum(slot.get('buffer',torch.empty(0)).numel() for slot in stream.store.prefetcher.slots),
            child_graphs=len(stream.overlay.engines),parent_graphs=len(stream.engines))
        row=dict(stage=stage,allocated_gib=torch.cuda.memory_allocated()/2**30,
                 reserved_gib=torch.cuda.memory_reserved()/2**30,free_gib=torch.cuda.mem_get_info()[0]/2**30,
                 parts={k:(v/2**30 if 'graphs' not in k else v) for k,v in sizes.items()},**extra)
        rows.append(row);atomic(OUT/'grown_workspace.json',dict(rows=rows));event(**row)
    report('grown_workspace_setup')
    # First compile all child shapes: graph-held allocations can accumulate.
    keys={}
    for groups in stream.overlay.groups.values():
        for group in groups:keys[(group['second'],group['batch'])]=group
    for j,group in enumerate(keys.values()):
        stream.overlay.engine(group)
        if j%50==0:report('grown_workspace_child_graphs',compiled=j+1,total=len(keys))
    report('grown_workspace_compiled',total=len(keys))
    candidates=[i for i,p in enumerate(stream.plans) if p['second'] in (1,8,24)]
    for pi in candidates[:a.parts]:
        plan=stream.plans[pi];e=stream.engine(plan);own=[d.new_ones(plan['batch'],len(d)) for _ in (0,1)]
        roots=[v*x for v in own]
        for it in range(3):
            for seat in (0,1):
                stream.store.load(pi,e)
                stream.overlay.prepare(pi,e,seat,own,[x,x],it)
                e.run_half(seat,roots,own,it);stream.store.save_half(pi,e,seat)
            report('grown_workspace_cycle',partition=pi,update=it+1)
        stream.store.prefetcher.clear();gc.collect();torch.cuda.empty_cache()
    report('grown_workspace_passed')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--parts',type=int,default=3);main(p.parse_args())
