"""Measured end-to-end load/half-pass/save costs for a large suffix."""
import argparse
import time
import torch
from torch.profiler import profile,ProfilerActivity,record_function
from scripts.run_pbs_continuation_policy import load
from scripts.pbs_six_common import OUT,atomic,event
from scripts.pbs_stream_engine import Arena,StreamEngine,uniform_counts
from scripts.pbs_gpu_state import GPUStateCodec,RegretStore


@torch.no_grad()
def main(a):
    d,t,c,net,_=load('game',512);torch.set_num_threads(a.threads)
    n,l,edges=uniform_counts(68-a.second)
    plan=dict(second=a.second,batch=a.batch,nodes=n,leaves=l,edges=edges)
    arena=Arena([plan],len(d));e=StreamEngine(arena,d,t,net,a.second,a.batch);e.compile_halves()
    codec=GPUStateCodec('ANS',a.precision,hands=len(d),host_mode=a.host_mode);store=RegretStore(codec)
    roots=[d.new_full((a.batch,len(d)),1/len(d)) for _ in (0,1)];prefix=[torch.ones_like(z) for z in roots]
    for iteration in range(16):
        for seat in (0,1):e.run_half(seat,roots,prefix,iteration)
    store.save_half(0,e,0);store.save_half(0,e,1);torch.cuda.synchronize()
    rows=[]
    with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as prof:
        for iteration in range(a.repeats):
            for seat in (0,1):
                start=time.perf_counter()
                with record_function('STATE_LOAD'):store.load(0,e)
                torch.cuda.synchronize();after_load=time.perf_counter()
                with record_function('CFR_HALF'):e.run_half(seat,roots,prefix,iteration+16)
                torch.cuda.synchronize();after_solve=time.perf_counter()
                with record_function('STATE_SAVE'):store.save_half(0,e,seat)
                torch.cuda.synchronize();after_save=time.perf_counter()
                row=dict(iteration=iteration,seat=seat,load=after_load-start,solve=after_solve-after_load,
                         save=after_save-after_solve,total=after_save-start,state_gib=store.bytes/2**30)
                rows.append(row);event(stage='stream_cycle_profile',**row)
    tag=f'{a.precision}_{a.host_mode}'
    (OUT/f'cycle_profile_{tag}.txt').write_text(prof.key_averages().table(sort_by='self_cpu_time_total',row_limit=35))
    atomic(OUT/f'cycle_profile_{tag}.json',dict(rows=rows,second=a.second,batch=a.batch,threads=a.threads))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--second',type=int,default=1);p.add_argument('--batch',type=int,default=1)
    p.add_argument('--precision',default='fixed12');p.add_argument('--threads',type=int,default=8)
    p.add_argument('--host-mode',choices=['pageable','staged','pinned','slab'],default='staged')
    p.add_argument('--repeats',type=int,default=3);main(p.parse_args())
