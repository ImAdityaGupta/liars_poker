"""Prefetched and synchronous fixed12 stores must produce identical updates."""
import gc
import torch
from scripts.pbs_continuation_game_engine import ContinuationGameBank
from scripts.pbs_streaming_opening import StreamingOpening
from scripts.pbs_gpu_state import state_arrays
from scripts.pbs_six_common import OUT,atomic,event


@torch.no_grad()
def main(predecode=False):
    torch.set_num_threads(4);torch.manual_seed(291129)
    k,h=12,13;d=torch.rand(h,h,device='cuda');d=(d+d.T)/2;d/=d.sum()
    truth=(torch.rand(h,h,k,device='cuda')>.5).float();truth=torch.maximum(truth,truth.transpose(0,1))
    net=ContinuationGameBank(d,truth,torch.rand(k,2,2,h,h,device='cuda')*2-1)
    x=torch.rand(1,h,device='cuda')*.1;y=torch.rand_like(x)*.2;x[0,0]=0;y[0,1]=0
    args=dict(target_nodes=180,max_batch=3,precision='fixed12',algorithm='ANS',host_mode='slab',fast_storage=predecode)
    a=StreamingOpening(d,truth,net,x,y,**args)
    b=StreamingOpening(d,truth,net,x,y,prefetch=True,**args)
    b.store.prefetcher.predecode=predecode
    rows=[]
    for stop in (1,8,32,128):
        a.advance(stop-a.iteration);b.advance(stop-b.iteration)
        errors=[]
        for za,zb in zip([*a.top.reg,*a.top.sums],[*b.top.reg,*b.top.sums]):
            errors.append(float((za-zb).abs().max()));torch.testing.assert_close(za,zb,atol=0,rtol=0)
        for pi in range(len(a.plans)):
            ea=a.load_part(pi);eb=b.load_part(pi)
            for (_,za),(_,zb) in zip(state_arrays(ea),state_arrays(eb)):
                if za.numel():
                    errors.append(float((za-zb).abs().max()));torch.testing.assert_close(za,zb,atol=0,rtol=0)
        rows.append(dict(updates=stop,max_error=max(errors)));event(stage='prefetch_parity',**rows[-1])
    atomic(OUT/('predecode_parity.json' if predecode else 'prefetch_parity.json'),dict(passed=True,rows=rows))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--predecode',action='store_true');a=p.parse_args();main(a.predecode)
