"""Switch topology/state repeatedly through a shared GPU arena and graph pool."""
import gc
import torch
from scripts.pbs_six_common import OUT,atomic,event
from scripts.pbs_stream_engine import Arena,StreamEngine,uniform_counts
from scripts.pbs_partition_reference import HalfPassEngine
from scripts.pbs_large_tree import LargeTree
from scripts.pbs_continuation_game_engine import ContinuationGameBank


def arrays(e):return [*e.reg,e.choice_reg,e.response_reg]


@torch.no_grad()
def main():
    assert torch.cuda.is_available();torch.set_num_threads(1);torch.manual_seed(291129)
    torch.set_float32_matmul_precision('highest')
    k,h=11,7;d=torch.rand(h,h,device='cuda');d=(d+d.T)/2;d/=d.sum()
    t=(torch.rand(h,h,k,device='cuda')>.5).float();t=torch.maximum(t,t.transpose(0,1))
    net=ContinuationGameBank(d,t,torch.rand(k,2,2,h,h,device='cuda')*2-1)
    plans=[]
    for last,b in [(1,1),(3,2),(7,3),(9,1)]:
        n,l,edges=uniform_counts(k-last-1)
        plans.append(dict(second=last,batch=b,nodes=n,leaves=l,edges=edges))
    arena=Arena(plans,h,leaf_rows=128);engines=[];states=[]
    for plan in plans:
        last,b=plan['second'],plan['batch']
        e=StreamEngine(arena,d,t,net,last,b);e.compile_halves()
        reference=HalfPassEngine(LargeTree(k,last,0,'cuda',4,[]),d,t,b,net=net,graph=False)
        x=d.new_full((b,h),1/h);reference.compile(x,x);reference.discard_average_storage()
        engines.append((e,reference));states.append([z.cpu() for z in arrays(e)])
    maximum=0.
    for step in range(32):
        for i,(e,ref) in enumerate(engines):
            e.activate()
            for dst,src in zip(arrays(e),states[i]):dst.copy_(src)
            for s in (0,1):e.normalize(e.reg[s],s,out=e.p[s])
            roots=[torch.rand_like(e.base[s])*.1 for s in (0,1)]
            prefix=[torch.rand_like(e.base[s]) for s in (0,1)]
            for seat in (0,1):
                for s in (0,1):ref.normalize(ref.reg[s],s,out=ref.p[s])
                expected=ref.half_pass(seat,roots,prefix)
                got=e.run_half(seat,roots,prefix,step).clone()
                torch.testing.assert_close(got,expected,atol=2e-7,rtol=2e-5)
                maximum=max(maximum,float((got-expected).abs().max()))
                for a,b in zip(arrays(e),arrays(ref)):torch.testing.assert_close(a,b,atol=2e-7,rtol=2e-5)
            states[i]=[z.cpu() for z in arrays(e)];ref.counter.add_(1)
        if step in (0,7,31):event(stage='stream_arena_parity',updates=step+1,max_value_error=maximum)
    result=dict(passed=True,updates=32,shapes=len(plans),max_value_error=maximum,
                arena_bytes=arena.bytes,peak_gib=torch.cuda.max_memory_allocated()/2**30)
    atomic(OUT/'arena_parity.json',result);event(stage='stream_arena_passed',**result)


if __name__=='__main__':main()
