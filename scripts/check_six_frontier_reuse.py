"""Reuse exact solver storage across unrelated PBSs, then tune the larger batch."""
import gc,time
import torch
from scripts.label_six_frontier import setup,inputs,tree_for,inspect
from scripts.pbs_six_frontier_study import OUT,atomic,event
from scripts.pbs_continuation_game_engine import ContinuationGameEngine

@torch.no_grad()
def main(parity_only=False):
    rows=inputs(OUT/'inputs_expanded.pt');d,t,c,net=setup();parity=[];bench=[]
    for last in (16,28):
        rr=[r for r in rows if r['last']==last and r['family']=='train']
        tree=tree_for(last,rows,d,t,net,16384);part=[rr[i%len(rr)] for i in range(8)]
        x=torch.stack([r['x'] for r in part]).to(d);y=torch.stack([r['y'] for r in part]).to(d)
        xx=x.roll(2,0);yy=y.roll(3,0)
        e=ContinuationGameEngine(tree,d,t,8,net=net,graph=True);e.compile(x,y);e.advance(64)
        e.configure(xx,yy)
        assert int(e.counter)==0
        for z in [*e.reg,*e.sums,e.choice_reg,e.choice_sum,e.response_reg,e.response_sum,*e.value_sum]:assert torch.count_nonzero(z)==0
        e.advance(128);v,gap=inspect(e,xx,yy);saved=[z.cpu() for z in (*v,gap,*e.reg,*e.sums)]
        old_values,old_gap=inspect(e,xx,yy,reuse_workspace=False)
        for a,b in zip((*v,gap),(*old_values,old_gap)):torch.testing.assert_close(a,b,rtol=0,atol=0)
        del old_values,old_gap
        e.close();del e,v,gap;gc.collect();torch.cuda.empty_cache()
        e=ContinuationGameEngine(tree,d,t,8,net=net,graph=True);e.compile(xx,yy);e.advance(128)
        v,gap=inspect(e,xx,yy);error=0.
        for a,b in zip(saved,(*v,gap,*e.reg,*e.sums)):
            error=max(error,float((a-b.cpu()).abs().max()));torch.testing.assert_close(a,b.cpu(),rtol=2e-5,atol=2e-6)
        parity.append(dict(last=last,max_error=error));e.close();del e,v,gap,tree,saved;gc.collect();torch.cuda.empty_cache()
    atomic(OUT/'inspection_reuse_check.json',dict(passed=True,parity=parity))
    if parity_only:return
    for last in (10,16,28,44):
        rr=[r for r in rows if r['last']==last and r['family']=='train'];tree=tree_for(last,rows,d,t,net,65536)
        prior=None
        for batch in (16,24,32,48,64):
            if prior and prior['peak_gib']*batch/prior['batch']>28.5:break
            part=[rr[i%len(rr)] for i in range(batch)];x=torch.stack([r['x'] for r in part]).to(d);y=torch.stack([r['y'] for r in part]).to(d)
            torch.cuda.reset_peak_memory_stats();e=ContinuationGameEngine(tree,d,t,batch,net=net,graph=True)
            tick=time.perf_counter();e.compile(x,y);torch.cuda.synchronize();compile_seconds=time.perf_counter()-tick
            tick=time.perf_counter();e.advance(128);torch.cuda.synchronize();seconds=time.perf_counter()-tick
            tick=time.perf_counter();v,gap=inspect(e,x,y);torch.cuda.synchronize();inspection_seconds=time.perf_counter()-tick
            del v,gap
            tick=time.perf_counter();e.configure(x.roll(1,0),y.roll(2,0));torch.cuda.synchronize();reset_seconds=time.perf_counter()-tick
            prior=dict(last=last,batch=batch,compile_seconds=compile_seconds,reset_seconds=reset_seconds,
                seconds_per_label_512=(seconds*4+inspection_seconds)/batch,inspection_seconds=inspection_seconds,
                peak_gib=torch.cuda.max_memory_allocated()/2**30)
            bench.append(prior);event(stage='reuse_benchmark',**prior)
            atomic(OUT/'reuse_check.json',dict(parity=parity,benchmark=bench,passed=True))
            e.close();del e;gc.collect();torch.cuda.empty_cache()
        del tree;gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--parity-only',action='store_true');a=p.parse_args();main(a.parity_only)
