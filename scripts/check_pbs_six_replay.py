"""Verify exact delayed averaging from the upper-tree reach trace."""
import argparse
import torch
from scripts.pbs_six_common import OUT,atomic,event
from scripts.pbs_partition_reference import PartitionReference
from scripts.pbs_continuation_game_engine import ContinuationGameBank


@torch.no_grad()
def main(a):
    torch.set_num_threads(1);torch.manual_seed(291129);torch.set_float32_matmul_precision('highest')
    assert torch.cuda.is_available()
    d=torch.rand(5,5,device='cuda');d=(d+d.T)/2;d/=d.sum()
    t=(torch.rand(5,5,8,device='cuda')>.5).float()
    net=ContinuationGameBank(d,t,torch.rand(8,2,2,5,5,device='cuda')*2-1)
    x=torch.rand(1,5,device='cuda');y=torch.rand_like(x);x[0,0]=0;y[0,1]=0
    for actor in (0,1):
        live=PartitionReference(d,t,net,6,x,y,actor=actor,record=True)
        compact=PartitionReference(d,t,net,6,x,y,actor=actor,averages=False)
        live.advance(a.updates);compact.advance(a.updates)
        maximum=0.
        for i,(_,history,expected) in enumerate(live.parts):
            train=compact.parts[i][2]
            for aa,bb in zip(expected.reg,train.reg):assert torch.equal(aa,bb)
            for name in ('choice_reg','response_reg'):assert torch.equal(getattr(expected,name),getattr(train,name))
            e=live.make(expected.tree.last,actor,4,x,y)
            for step,pref in enumerate(live.trace):
                own=[p[:,i].to(d.device) for p in pref]
                roots=[r*p for r,p in zip((x,y),own)]
                e.half_pass(step%2,roots,own)
                if step%2:e.counter.add_(1)
            for name in ('reg','sums','p'):
                for aa,bb in zip(getattr(expected,name),getattr(e,name)):
                    assert torch.equal(aa,bb), (actor,history,name)
            for name in ('choice_reg','response_reg','choice_sum','response_sum'):
                aa,bb=getattr(expected,name),getattr(e,name)
                assert torch.equal(aa,bb),(actor,history,name)
            e.close()
        live.close();compact.close()
        event(stage='replay_average_passed',actor=actor,updates=a.updates,bitwise_identical=True)
    atomic(OUT/'replay_parity.json',dict(passed=True,updates=a.updates,bitwise_identical=True))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--updates',type=int,default=64);main(p.parse_args())
