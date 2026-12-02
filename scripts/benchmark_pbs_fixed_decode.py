"""Check whether constant reciprocal decoding avoids expensive exact divide."""
import time
import torch
import triton as tr
import triton.language as tl
from scripts.pbs_regret_codec import ScaledFixed
from scripts.pbs_six_common import OUT,atomic,event


@tr.jit
def decode_fast(Q,S,X,N:tl.constexpr,BITS:tl.constexpr,B:tl.constexpr):
    block=tl.program_id(0);i=block*B+tl.arange(0,B)
    q=tl.load(Q+i,i<N,0).to(tl.float32);scale=tl.load(S+block);levels=(1<<BITS)-1
    x=(q*(1./levels))*scale;x=tl.where(q==levels,scale,x)
    tl.store(X+i,x,i<N)


@torch.no_grad()
def main():
    torch.manual_seed(291129);n=256*1024*1024;x=torch.rand(n,device='cuda')*1e-9
    codec=ScaledFixed(x);step=torch.zeros((),device=x.device);codec.encode(x,step)
    ref=torch.empty_like(x);fast=torch.empty_like(x);rows=[]
    calls=[('exact_divide',lambda:codec.decode(ref)),('reciprocal',lambda:decode_fast[(len(codec.scale),)](
        codec.q,codec.scale,fast,n,12,256,enable_fp_fusion=False))]
    for name,fn in calls:
        for _ in range(5):fn()
        torch.cuda.synchronize();start=time.perf_counter()
        for _ in range(20):fn()
        torch.cuda.synchronize();row=dict(name=name,seconds=(time.perf_counter()-start)/20);rows.append(row);event(stage='fixed_decode_timing',**row)
    error=float((fast-ref).abs().max());q=codec.q.clone();scale=codec.scale.clone()
    for _ in range(100):
        step.add_(1);codec.encode(fast,step);calls[1][1]()
    assert torch.equal(q,codec.q) and torch.equal(scale,codec.scale),'Unchanged state drifted'
    atomic(OUT/'fixed_decode.json',dict(rows=rows,max_error=error,idempotent=True))


if __name__=='__main__':main()
