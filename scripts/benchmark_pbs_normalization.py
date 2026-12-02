"""Sweep action-count buckets and hand tile sizes against the legacy kernel."""
import time
import torch
from scripts.run_pbs_continuation_policy import load
from scripts.pbs_stream_engine import Arena,StreamEngine,uniform_counts
from scripts.pbs_large_choice import LargeChoiceEngine
from scripts.pbs_six_common import OUT,atomic,event


@torch.no_grad()
def main():
    d,t,c,net,_=load('game',512);torch.set_num_threads(8)
    n,l,edges=uniform_counts(67);arena=Arena([dict(second=1,batch=1,nodes=n,leaves=l,edges=edges)],len(d))
    e=StreamEngine(arena,d,t,net,1);e.activate();rows=[]
    for seat in (0,1):
        z=e.reg[seat];z.uniform_();z[z<.5]=0
        reference=LargeChoiceEngine.normalize(e,z,seat)
        for tile in (None,32,64,128,256):
            if tile is not None:e.normalize_tile=tile
            fn=(lambda:LargeChoiceEngine.normalize(e,z,seat,out=e.p[seat])) if tile is None else (lambda:e.normalize(z,seat,out=e.p[seat]))
            for _ in range(3):fn()
            torch.cuda.synchronize();start=time.perf_counter()
            for _ in range(20):fn()
            torch.cuda.synchronize();seconds=(time.perf_counter()-start)/20
            torch.testing.assert_close(reference,e.p[seat],atol=1e-7,rtol=1e-6)
            row=dict(seat=seat,tile=tile,seconds=seconds,max_error=float((reference-e.p[seat]).abs().max()))
            rows.append(row);event(stage='normalization_sweep',**row)
        del reference
    atomic(OUT/'normalization.json',dict(rows=rows))


if __name__=='__main__':main()
