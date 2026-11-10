import pytest
import torch
from scripts.pbs18_core import game18,Tree
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs55_bounded_value import BoundedCompactValue
from scripts.pbs_internal_targets import AveragedBaseEngine


@pytest.mark.parametrize('actor',[0,1])
@torch.no_grad()
def test_internal_values_match_generic_backups_at_average_and_reset(actor):
    d,t,c=(v.double() for v in game18())
    net=BoundedCompactValue(d,t,c,width=24).double().eval()
    tree=SharedMassTree(d,t,12,actor,depth=2);tree.uniform=tree.uniform.double()
    e=AveragedBaseEngine(tree,net,2,refresh=1,graph=False)
    x=torch.rand(2,len(d),dtype=d.dtype);x/=x.sum(1,keepdim=True)
    y=torch.rand_like(x);y/=y.sum(1,keepdim=True)
    r=e.run(x,y,32,trace=True);got=e.child_targets()
    trace=r['trace'].reshape(32,2,tree.e,tree.h)
    w=torch.arange(1,33,dtype=d.dtype);avg=(trace*w[:,None,None,None]).sum(0)/w.sum()
    torch.testing.assert_close(got['averaged_policy'],avg,atol=1e-12,rtol=1e-12)
    ref=Tree(d,t,12,actor,depth=2);rr=ref.reaches(avg,x,y);v,_=ref.backup(avg,rr,model=net)
    edges=ref.levels[0]['edges'];nodes=ref.child[edges[ref.column[edges]>0]]
    for seat in (0,1):
        opp=rr[1-seat][:,nodes]@(d.T if seat==0 else d)
        expected=v[seat][:,nodes]/opp.clamp_min(1e-30)
        torch.testing.assert_close(got[f'v{seat}'],expected,atol=1e-12,rtol=1e-12)
    e.run(x,y,32)
    again=e.child_targets()
    torch.testing.assert_close(got['v0'],again['v0'],atol=1e-12,rtol=1e-12)
