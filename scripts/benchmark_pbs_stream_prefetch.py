"""Measure many independent stored prefixes, including overlapped PCIe DMA."""
import argparse
import gc
import statistics
import time
import torch
from scripts.run_pbs_continuation_policy import load
from scripts.pbs_stream_engine import Arena,StreamEngine,uniform_counts
from scripts.pbs_gpu_state import GPUStateCodec,RegretStore
from scripts.pbs_six_common import OUT,atomic,event


@torch.no_grad()
def main(a):
    torch.set_num_threads(8);d,t,c,net,_=load('game',512)
    n,l,edges=uniform_counts(68-a.second)
    plan=dict(second=a.second,batch=a.batch,nodes=n,leaves=l,edges=edges)
    arena=Arena([plan],len(d),leaf_rows=a.leaf_rows)
    e=StreamEngine(arena,d,t,net,a.second,a.batch);e.fast_cf=a.fast_cf;e.compile_halves()
    codec=GPUStateCodec('ANS','fixed12',hands=len(d),host_mode='slab');store=RegretStore(codec)
    codec.split12=a.split12;codec.reuse_output=a.reuse_output;codec.share_quant=a.share_quant
    store.async_parents=a.async_d2h
    codec.async_slots=a.async_slots
    codec.fused_pack=a.fused_pack;codec.fused_normalize=a.fused_normalize
    roots=[d.new_full((a.batch,len(d)),1/len(d)) for _ in (0,1)]
    prefix=[torch.ones_like(z) for z in roots]
    for it in range(16):
        for seat in (0,1):e.run_half(seat,roots,prefix,it)
    # Distinct payloads, so the benchmark really transfers the data.
    for key in range(a.parts):
        store.save_half(key,e,0);store.save_half(key,e,1)
    rows=[];it=16
    for use in ((True,True) if a.prefetch_only else (False,True,False,True)):
        if use:store.enable_prefetch()
        elif store.prefetcher is not None:store.prefetcher.clear();store.prefetcher=None
        for repeat in range(3):
            torch.cuda.synchronize();start=time.perf_counter()
            for seat in (0,1):
                store.prefetch(0)
                for key in range(a.parts):
                    store.load(key,e)
                    if key+1<a.parts:store.prefetch(key+1)
                    e.run_half(seat,roots,prefix,it);store.save_half(key,e,seat,defer_sync=a.async_d2h)
            torch.cuda.synchronize();it+=1
            row=dict(prefetch=use,repeat=repeat,seconds=time.perf_counter()-start,
                     state_gib=store.bytes/2**30,gpu_allocated_gib=torch.cuda.memory_allocated()/2**30)
            rows.append(row);event(stage='prefetch_benchmark',second=a.second,batch=a.batch,**row)
    result=dict(second=a.second,batch=a.batch,parts=a.parts,leaf_rows=a.leaf_rows,rows=rows,
                median_seconds={str(use):statistics.median(r['seconds'] for r in rows if r['prefetch']==use and r['repeat']>0)
                                for use in sorted(set(r['prefetch'] for r in rows))},split12=a.split12,reuse_output=a.reuse_output,share_quant=a.share_quant,async_d2h=a.async_d2h)
    suffix=('_split' if a.split12 else '')+('_reuse' if a.reuse_output else '')+('_shared' if a.share_quant else '')
    if a.async_d2h:suffix+='_async'
    if a.async_slots>1:suffix+=f'_slots{a.async_slots}'
    if a.fused_pack:suffix+='_fusedpack'
    if a.fused_normalize:suffix+='_fusednorm'
    if a.fast_cf:suffix+='_cf'
    atomic(OUT/f'prefetch_benchmark_{a.second}_{a.batch}_{a.leaf_rows}{suffix}.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--second',type=int,default=8)
    p.add_argument('--batch',type=int,default=1);p.add_argument('--parts',type=int,default=8)
    p.add_argument('--leaf-rows',type=int,default=16384);p.add_argument('--split12',action='store_true')
    p.add_argument('--reuse-output',action='store_true');p.add_argument('--prefetch-only',action='store_true')
    p.add_argument('--share-quant',action='store_true');p.add_argument('--async-d2h',action='store_true')
    p.add_argument('--async-slots',type=int,default=1)
    p.add_argument('--fused-pack',action='store_true');p.add_argument('--fused-normalize',action='store_true')
    p.add_argument('--fast-cf',action='store_true')
    main(p.parse_args())
