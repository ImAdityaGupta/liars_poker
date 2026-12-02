"""Policy size after substantial local learning, including byte-shuffle coding."""
import argparse
import gc
import time
import numpy as np
import torch
import zstandard as zstd
from scripts.run_pbs_continuation_policy import load
from scripts.pbs_stream_engine import Arena,StreamEngine,uniform_counts
from scripts.pbs_regret_codec import make_codec
from scripts.pbs_gpu_state import state_arrays
from scripts.pbs_paged_policy import suffix_export
from scripts.pbs_six_common import OUT,atomic,event


def sizes(tensors):
    results={}
    for dtype in (np.float32,np.float16):
        for shuffled in (False,True):
            count=0;codec=zstd.ZstdCompressor(level=3,write_checksum=True)
            for tensor in tensors:
                flat=tensor.detach().cpu().numpy().reshape(-1)
                for begin in range(0,len(flat),4*2**20):
                    arr=np.asarray(flat[begin:begin+4*2**20],dtype=dtype)
                    data=arr.view(np.uint8).reshape(-1,arr.itemsize)
                    data=data.T.copy() if shuffled else data
                    count+=len(codec.compress(data.tobytes()))
            results[np.dtype(dtype).name+('_shuffle' if shuffled else '')]=count
    return results


@torch.no_grad()
def main(a):
    torch.set_num_threads(8);d,t,c,net,_=load('game',512)
    n,l,edges=uniform_counts(68-a.second);plan=dict(second=a.second,batch=1,nodes=n,leaves=l,edges=edges)
    arena=Arena([plan],len(d),averages=True);e=StreamEngine(arena,d,t,net,a.second,1);e.compile_halves()
    roots=[d.new_full((1,len(d)),1/len(d)) for _ in (0,1)];prefix=[torch.ones_like(z) for z in roots]
    quant={name:make_codec(z,'fixed12',291129+i*131) for i,(name,z) in enumerate(state_arrays(e))}
    rows=[];count=0;start=time.perf_counter()
    for target in a.updates:
        for iteration in range(count,target):
            for seat in (0,1):
                e.run_half(seat,roots,prefix,iteration)
                for name,z in state_arrays(e):
                    if name in (f'reg{seat}','choice' if seat==0 else 'response'):quant[name].roundtrip(z,e.counter)
                e.normalize(e.reg[seat],seat,out=e.p[seat])
        count=target;torch.cuda.synchronize();elapsed=time.perf_counter()-start
        p,bounds=suffix_export(e,roots)
        row=dict(second=a.second,updates=target,solve_seconds=elapsed,bytes=sizes([*p,*bounds]),
                 policy_zero_fraction=[float((v==0).float().mean()) for v in p])
        rows.append(row);atomic(OUT/f'policy_storage_{a.second}.json',dict(rows=rows));event(stage='policy_storage',**row)
        del p,bounds
        # Export is read-only, but e.average() can allocate a separate policy;
        # the current regret-matched probabilities remain the training input.


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--second',type=int,default=16)
    p.add_argument('--updates',type=int,nargs='+',default=[64,256,1024]);main(p.parse_args())
