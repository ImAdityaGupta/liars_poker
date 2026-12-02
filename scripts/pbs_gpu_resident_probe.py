"""Optional bounded benchmark of exact GPU-resident compressed parent frames."""
import json
import time
import torch
from scripts.pbs_gpu_state import RegretFrame,state_arrays
from scripts.pbs_six_common import atomic,event

def migrate(store,budget):
    torch.cuda.synchronize()
    if store.prefetcher is not None:store.prefetcher.clear()
    used=0;parents=0
    # Complete parents avoid redundant prefetch of partially cached frames.
    for key,frames in store.frames.items():
        if not isinstance(key,int):continue
        size=sum(f.payload.numel()*f.payload.element_size()+(0 if f.scale is None else f.scale.numel()*4) for f in frames.values() if f is not None)
        if used+size>budget:continue
        if torch.cuda.mem_get_info()[0]<size+10*2**30:break
        for name,f in list(frames.items()):
            if f is None:continue
            old=f.bytes
            g=RegretFrame(f.payload.to('cuda'),None if f.scale is None else f.scale.to('cuda'),f.numel,f.shape,f.precision,raw12=f.raw12,split12=f.split12)
            torch.cuda.synchronize()
            if store.codec.pool:
                store.codec.pool.release(f.payload_slot);store.codec.pool.release(f.scale_slot)
            frames[name]=g;store.bytes+=g.bytes-old
        used+=size;parents+=1
    return dict(resident_gib=used/2**30,parents=parents)

def smoke():
    from scripts.pbs_continuation_game_engine import ContinuationGameBank
    from scripts.pbs_streaming_opening import StreamingOpening
    torch.manual_seed(829);h=13;k=12
    d=torch.rand(h,h,device='cuda');d=(d+d.T)/2;d/=d.sum()
    t=(torch.rand(h,h,k,device='cuda')>.5).float();t=torch.maximum(t,t.transpose(0,1))
    net=ContinuationGameBank(d,t,torch.rand(k,2,2,h,h,device='cuda')*2-1)
    x=d.new_full((1,h),1/h)
    opts=dict(target_nodes=180,max_batch=3,precision='fixed12',algorithm='ANS',host_mode='slab',prefetch=True,fast_storage=True,fused_pack=True)
    a=StreamingOpening(d,t,net,x,x,**opts);b=StreamingOpening(d,t,net,x,x,**opts)
    a.advance(8);b.advance(8);resident=migrate(b.store,2**30)
    assert resident['parents']>0
    for step in (9,16,32):
        a.advance(step-a.iteration);b.advance(step-b.iteration)
        for u,v in zip([*a.top.reg,*a.top.sums],[*b.top.reg,*b.top.sums]):torch.testing.assert_close(u,v,atol=0,rtol=0)
        for pi in range(len(a.plans)):
            ea=a.load_part(pi);eb=b.load_part(pi)
            for (_,u),(_,v) in zip(state_arrays(ea),state_arrays(eb)):
                torch.testing.assert_close(u,v,atol=0,rtol=0)
    return dict(passed=True,updates=32,**resident)

def demigrate(store):
    torch.cuda.synchronize()
    for frames in store.frames.values():
        for name,f in list(frames.items()):
            if f is None or not f.payload.is_cuda:continue
            payload,ps=store.codec.pool.allocate(f.payload.numel(),f.payload.dtype)
            scale=ss=None
            if f.scale is not None:scale,ss=store.codec.pool.allocate(f.scale.numel(),f.scale.dtype)
            payload.copy_(f.payload,non_blocking=True)
            if scale is not None:scale.copy_(f.scale,non_blocking=True)
            torch.cuda.synchronize()
            g=RegretFrame(payload,scale,f.numel,f.shape,f.precision,ps,ss,f.raw12,f.split12)
            frames[name]=g;store.bytes+=g.bytes-f.bytes
    torch.cuda.empty_cache()

@torch.no_grad()
def run(stream,folder,timer):
    stream.trace_writer=None;timer.enabled=False
    gate=smoke();atomic(folder/'resident_smoke.json',gate)
    torch.cuda.empty_cache()
    selected=migrate(stream.store,48*2**30)
    rows=[]
    for i in range(5):
        timer.enabled=i==4
        start=time.perf_counter();stream.advance(1,record=False);torch.cuda.synchronize()
        row=dict(update=stream.iteration,seconds=time.perf_counter()-start,gpu_gib=torch.cuda.memory_allocated()/2**30,
                 free_gpu_gib=torch.cuda.mem_get_info()[0]/2**30)
        rows.append(row);atomic(folder/'resident_timing.json',dict(**selected,rows=rows))
        event(stage='gpu_resident_benchmark',**selected,**row)
        if timer.enabled:atomic(folder/'resident_phases.json',timer.finish())
    demigrate(stream.store);timer.enabled=False
    controls=[]
    for i in range(3):
        start=time.perf_counter();stream.advance(1,record=False);torch.cuda.synchronize()
        controls.append(dict(update=stream.iteration,seconds=time.perf_counter()-start))
        atomic(folder/'resident_followup_control.json',dict(rows=controls))
