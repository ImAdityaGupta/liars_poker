"""Exact storage equivalence across sizes, reused outputs, and raw frames."""
import torch
from scripts.pbs_gpu_state import GPUStateCodec
from scripts.pbs_six_common import OUT,atomic,event


@torch.no_grad()
def main():
    torch.manual_seed(9129);torch.set_num_threads(8)
    reference=GPUStateCodec('ANS','fixed12',host_mode='slab')
    candidates=[GPUStateCodec('ANS','fixed12',host_mode='slab',split12=split,reuse_output=reuse,share_quant=share)
                for split,reuse,share in ((False,True,False),(True,False,False),(True,True,False),(True,True,True))]
    fused=GPUStateCodec('ANS','fixed12',host_mode='slab',split12=True,reuse_output=True,share_quant=True)
    fused.fused_pack=True;candidates.append(fused)
    old=[{} for _ in range(1+len(candidates))];counter=torch.zeros((),device='cuda');rows=[]
    for step,n in enumerate((1,255,256,257,8193,3*2**20,101,5*2**20,3*2**20,8193)):
        z=torch.rand(n,device='cuda');z[z<.7]=0;z*=step+1;counter.fill_(step)
        for name in ('reg0','reg1','choice','response'):
            for raw in (False,True):
                outputs=[]
                for ci,codec in enumerate([reference,*candidates]):
                    prev=old[ci].get((name,raw))
                    if prev is not None and prev.shape!=tuple(z.shape):prev=None
                    frame=codec.save(z,name,counter,previous=prev,raw12=raw)
                    old[ci][name,raw]=frame
                    out=torch.empty_like(z);codec.load(frame,out,name);outputs.append(out)
                assert all(torch.equal(outputs[0],v) for v in outputs[1:]),(step,name,raw)
        rows.append(dict(step=step,numel=n,passed=True));event(stage='speed_storage_exact',**rows[-1])
    atomic(OUT/'speed_storage_exact.json',dict(rows=rows,passed=True))


if __name__=='__main__':main()
