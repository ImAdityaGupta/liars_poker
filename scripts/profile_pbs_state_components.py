"""Attribute transfer versus decompression versus normalization costs."""
import time
import torch
from nvidia import nvcomp
from scripts.run_pbs_continuation_policy import load
from scripts.pbs_stream_engine import Arena,StreamEngine,uniform_counts
from scripts.pbs_gpu_state import GPUStateCodec,RegretStore,state_arrays
from scripts.pbs_six_common import OUT,event,atomic


@torch.no_grad()
def main():
    d,t,c,net,_=load('game',512);torch.set_num_threads(8)
    n,l,edges=uniform_counts(67);arena=Arena([dict(second=1,batch=1,nodes=n,leaves=l,edges=edges)],len(d))
    e=StreamEngine(arena,d,t,net,1);e.compile_halves()
    roots=[d.new_full((1,len(d)),1/len(d)) for _ in (0,1)];prefix=[torch.ones_like(z) for z in roots]
    for it in range(16):
        for seat in (0,1):e.run_half(seat,roots,prefix,it)
    codec=GPUStateCodec('ANS','fixed12',hands=len(d),host_mode='slab');store=RegretStore(codec)
    store.save_half(0,e,0);store.save_half(0,e,1);torch.cuda.synchronize();rows=[]
    for name,z in state_arrays(e):
        frame=store.frames[0][name];packed=torch.empty_like(frame.payload,device='cuda');half=codec.half(z,name)
        out=half.q.view(torch.uint8);_,config=codec.configuration(out.numel())
        def measured(label,fn):
            for repeat in range(3):
                torch.cuda.synchronize();begin=time.perf_counter();fn();torch.cuda.synchronize()
                row=dict(name=name,part=label,repeat=repeat,seconds=time.perf_counter()-begin,
                         packed_bytes=frame.payload.numel(),raw_bytes=z.numel()*4)
                rows.append(row);event(stage='state_component',**row)
        measured('H2D',lambda:packed.copy_(frame.payload,non_blocking=True))
        measured('ANS_decode',lambda:codec.codec.decode(nvcomp.as_array(packed),out=nvcomp.as_array(out),decompression_config=config))
        half.scale.copy_(frame.scale)
        measured('dequantize',lambda:half.decode(z))
        if name.startswith('reg'):
            seat=int(name[-1]);measured('normalize',lambda:e.normalize(z,seat,out=e.p[seat]))
        del packed
    atomic(OUT/'state_components.json',dict(rows=rows,pool_reserved_gib=codec.pool.reserved/2**30,
                                          pool_used_gib=codec.pool.used/2**30))


if __name__=='__main__':main()
