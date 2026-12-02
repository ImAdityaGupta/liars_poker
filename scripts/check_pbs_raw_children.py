"""Bitwise packed12 versus ANS storage, including reuse and timing."""
import time
import torch
from scripts.pbs_gpu_state import GPUStateCodec
from scripts.pbs_six_common import OUT,atomic,event


@torch.no_grad()
def main():
    torch.set_num_threads(8);torch.manual_seed(291129)
    a=GPUStateCodec('ANS','fixed12',host_mode='slab');b=GPUStateCodec('ANS','fixed12',host_mode='slab')
    counter=torch.tensor(7.,device='cuda')
    for n in (1,2,255,256,257,4097,1048575):
        x=torch.rand(n,device='cuda')*torch.exp(torch.randn(n,device='cuda')*3);x[x<.1]=0
        f=a.save(x,'reg0',counter);g=b.save(x,'reg0',counter,raw12=True)
        y=torch.empty_like(x);z=torch.empty_like(x);a.load(f,y,'reg0');b.load(g,z,'reg0')
        torch.testing.assert_close(y,z,atol=0,rtol=0)
        # Switch formats while reusing the previous host allocation.
        f=a.save(y,'reg0',counter,previous=f,raw12=True)
        g=b.save(z,'reg0',counter,previous=g,raw12=False)
        a.load(f,y,'reg0');b.load(g,z,'reg0');torch.testing.assert_close(y,z,atol=0,rtol=0)
    rows=[]
    for n in (16384,262144,1048576):
        x=torch.rand(n,device='cuda');x[x<.7]=0;output=torch.empty_like(x)
        for raw in (False,True):
            codec=GPUStateCodec('ANS','fixed12',host_mode='slab');frame=None
            elapsed=0
            for it in range(30):
                counter.fill_(it);torch.cuda.synchronize();start=time.perf_counter()
                frame=codec.save(x,'choice',counter,previous=frame,raw12=raw);codec.load(frame,output,'choice')
                torch.cuda.synchronize()
                if it>=5:elapsed+=time.perf_counter()-start
            rows.append(dict(elements=n,raw12=raw,seconds=elapsed/25,bytes=frame.bytes))
    atomic(OUT/'raw_child_storage.json',dict(passed=True,rows=rows));event(stage='raw_child_storage_passed',rows=rows)


if __name__=='__main__':main()
