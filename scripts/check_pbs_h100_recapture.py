"""Exercise the actual warmed-solver command path, including graph retirement."""
import torch
from scripts.pbs_continuation_game_engine import ContinuationGameBank
from scripts.pbs_streaming_opening import StreamingOpening
from scripts.pbs_gpu_state import state_arrays
from scripts.pbs_h100_commands import command_loop
from scripts.pbs_six_common import OUT,atomic,event


@torch.no_grad()
def main():
    torch.set_num_threads(4);torch.manual_seed(161608)
    k,h=12,32;d=torch.rand(h,h,device='cuda');d=(d+d.T)/2;d/=d.sum()
    t=(torch.rand(h,h,k,device='cuda')>.5).float();t=torch.maximum(t,t.transpose(0,1))
    net=ContinuationGameBank(d,t,torch.rand(k,2,2,h,h,device='cuda')*2-1)
    x=d.new_full((1,h),1/h)
    opts=dict(target_nodes=180,max_batch=3,precision='fixed12',algorithm='ANS',host_mode='slab',
              prefetch=True,fast_storage=True,fused_pack=True,fast_cf=True)
    a=StreamingOpening(d,t,net,x,x,**opts);b=StreamingOpening(d,t,net,x,x,**opts)
    a.advance(4,record=False);b.advance(4,record=False)
    folder=OUT/'h100_recapture_gate';folder.mkdir(exist_ok=False)
    specs=[dict(kind='kernel',config=None,leaf_rows=32768),dict(kind='measure',label='resize1',updates=2),
           dict(kind='fast_calls',enabled=True),dict(kind='measure',label='fast_calls',updates=4),
           dict(kind='kernel',config=None,leaf_rows=16384),dict(kind='measure',label='resize2',updates=2),
           dict(kind='fast_calls',enabled=False),dict(kind='measure',label='restore',updates=2),dict(kind='stop')]
    for i,spec in enumerate(specs):atomic(folder/'requests'/f'{i:03d}.json',spec)
    results=[]
    def measure(label,n):
        a.advance(n,record=False);b.advance(n,record=False)
        for name in ('reg','p','sums','value_sum'):
            for aa,bb in zip(getattr(a.top,name),getattr(b.top,name)):torch.testing.assert_close(aa,bb,atol=0,rtol=0)
        for pi in range(len(a.plans)):
            ea=a.load_part(pi);eb=b.load_part(pi)
            for (_,aa),(_,bb) in zip(state_arrays(ea),state_arrays(eb)):torch.testing.assert_close(aa,bb,atol=0,rtol=0)
        results.append(dict(label=label,updates=b.iteration,exact=True));event(stage='h100_recapture_gate_progress',**results[-1])
    command_loop(b,folder,measure)
    atomic(folder/'complete.json',dict(passed=True,rows=results));event(stage='h100_recapture_gate',passed=True)


if __name__=='__main__':main()
