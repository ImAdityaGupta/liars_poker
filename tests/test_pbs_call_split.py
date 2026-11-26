import torch
from scripts.pbs18_core import game18
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_fixed_seat import SeatValue
from scripts.pbs_broad_avg import BroadAvgEngine
from scripts.pbs_call_split_diagnostic import CallSplitBroad


@torch.no_grad()
def test_call_split_matches_finite_difference_when_all_leaves_are_calls():
    torch.set_num_threads(1);torch.manual_seed(710)
    d,t,c=game18();d,t,c=d.double(),t.double(),c.double()
    net=SeatValue(d,t,c,width=16).double().eval()
    for p in net.trunk.parameters():p.zero_()
    x,y=torch.rand(2,len(d),dtype=d.dtype),torch.rand(2,len(d),dtype=d.dtype)
    for actor in (0,1):
        for depth in (2,3,4):
            tree=SharedMassTree(d,t,10,actor,depth=depth,shared_calls=True)
            base=BroadAvgEngine(tree,net,2,refresh=1,stable_numerics=True)
            split=CallSplitBroad(tree,net,2,refresh=1,stable_numerics=True)
            # Use prescribed profiles so ties cannot create a confounding policy
            # divergence; inspect the corrected leaf CFVs at every iteration.
            base.reset(x,y);split.reset(x,y)
            for it in range(1,16):
                p=tree.normalize_strategy(torch.rand_like(base.p))
                reach=tree.reaches(p,torch.ones_like(x),torch.ones_like(y))
                own=torch.where(base.actor_mask,reach[0][:,tree.parent],reach[1][:,tree.parent])
                for e in (base,split):
                    e.p.copy_(p);e.counter.fill_(it-1)
                    for seat in (0,1):e.sums[seat].add_(it*own*p)
                for seat in (0,1):
                    base.phase=split.phase=seat
                    avg=tree.normalize_strategy(base.sums[seat])
                    r=tree.reaches(avg,x,y)
                    one=tree.leaves(r,base)[seat];two=tree.leaves(r,split)[seat]
                    torch.testing.assert_close(one,two,atol=1e-15,rtol=1e-11)
