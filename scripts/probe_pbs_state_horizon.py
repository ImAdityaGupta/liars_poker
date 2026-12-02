"""Check compressed-state growth at longer local horizons with full support.

These are capacity probes, not policies or estimates of whole-game strength.
All hands retain positive prefix support to avoid optimistic CF-zero skips.
"""
import argparse
import gc
import time
import torch
from scripts.pbs_six_common import OUT,atomic,event
from scripts.pbs_six_frozen_game import frozen_game
from scripts.pbs_stream_engine import Arena,StreamEngine,uniform_counts
from scripts.pbs_gpu_state import GPUStateCodec,state_arrays
from scripts.pbs_regret_codec import make_codec


@torch.no_grad()
def main(a):
    d,t,c,net,_,_=frozen_game(OUT/a.tag,69);torch.set_num_threads(8)
    x=d.new_full((1,len(d)),1/len(d));own=d.new_ones(1,len(d));rows=[]
    for last in a.last:
        n,l,edges=uniform_counts(69-last-1,4)
        arena=Arena([dict(second=last,batch=1,nodes=n,leaves=l,edges=edges)],len(d))
        e=StreamEngine(arena,d,t,net,last);e.compile_halves()
        codecs={name:make_codec(z,'fixed12',291129+i*131) for i,(name,z) in enumerate(state_arrays(e))}
        packed=GPUStateCodec('ANS','fixed12',hands=len(d));start=time.perf_counter()
        marks=set([4,16,64,256,a.updates]);last_event=start
        for it in range(a.updates):
            for seat in (0,1):
                e.run_half(seat,[x,x],[own,own],it)
                for name,z in state_arrays(e):
                    if name in (f'reg{seat}','choice' if seat==0 else 'response'):codecs[name].roundtrip(z,e.counter)
                e.normalize(e.reg[seat],seat,out=e.p[seat])
            if it+1 in marks:
                frames=[packed.save(z,name,e.counter) for name,z in state_arrays(e)]
                total=sum(f.bytes for f in frames if f is not None)
                row=dict(last=last,updates=it+1,seconds=time.perf_counter()-start,bytes=total,
                         nodes=n,edges=sum(edges),bytes_per_frontier=total/max(1,l))
                rows.append(row);atomic(OUT/'state_horizon.json',dict(rows=rows));event(stage='state_horizon',**row)
                del frames
            elif time.perf_counter()-last_event>30:
                last_event=time.perf_counter();event(stage='state_horizon_progress',last=last,updates=it+1,target=a.updates)
        del e,arena,codecs,packed;gc.collect();torch.cuda.empty_cache()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='full69_growth_stress_v1')
    p.add_argument('--last',nargs='+',type=int,default=[8,24,40]);p.add_argument('--updates',type=int,default=512)
    main(p.parse_args())
