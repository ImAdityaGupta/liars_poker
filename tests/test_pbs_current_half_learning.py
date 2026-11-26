import pytest
import torch
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_half_oracle_audit import HalfOracleEngine
from scripts.pbs_current_half_learning import CurrentHalfEngine,CurrentHalfBroadEngine
from scripts.pbs18_core import normalize
from tests.test_pbs_simple_leaves import tiny


@pytest.mark.parametrize('actor',[0,1])
@pytest.mark.parametrize('depth',[2,4])
def test_current_backups_match_direct_network_tree(actor,depth):
    torch.set_num_threads(1);torch.manual_seed(161650)
    d,_,c=tiny();d=d.double();t=(torch.rand(len(d),len(d),8)>.5).double();t=torch.maximum(t,t.transpose(0,1))
    net=HalfCallValue(d,t,c, width=16).double().eval()
    tree=SharedMassTree(d,t,0,actor,depth=depth,shared_calls=True)
    x=normalize(torch.rand(2,len(d),dtype=d.dtype));y=normalize(torch.rand_like(x))
    p=tree.normalize_strategy(torch.rand(2,tree.e,len(d),dtype=d.dtype))
    reference,_=tree.backup(p,tree.reaches(p,x,y),model=net)
    if depth==2:
        e=CurrentHalfEngine(tree,net,2,graph=False,refresh=1)
        e.x.copy_(x);e.y.copy_(y);e.reset()
        p0,p1=e.unpack(p);e.p0.copy_(p0);e.p1.copy_(p1);_,_,values=e.backup()
    else:
        e=CurrentHalfBroadEngine(tree,net,2,graph=False,refresh=1);e.reset(x,y);e.p.copy_(p)
        reaches=tree.reaches(p,x,y);leaves=tree.leaves(reaches,e)
        values=tuple(e.backup_seat(p,reaches,s,leaves[s])[0][:,0] for s in (0,1))
    for s in (0,1):torch.testing.assert_close(values[s],reference[s][:,0],atol=1e-10,rtol=1e-9)


def test_zero_correction_matches_current_half_oracle_and_linear_sample_phase():
    torch.set_num_threads(1);torch.manual_seed(161651)
    d,t,c=tiny();net=HalfCallValue(d,t,c,width=16).eval()
    torch.nn.init.zeros_(net.trunk[-1].weight);torch.nn.init.zeros_(net.trunk[-1].bias)
    tree=SharedMassTree(d,t,0,0,depth=2,shared_calls=True)
    x=normalize(torch.rand(2,len(d)));y=normalize(torch.rand_like(x))
    a=CurrentHalfEngine(tree,net,2,graph=False,refresh=1)
    b=HalfOracleEngine(tree,net,2,graph=False,refresh=1,oracle_mode='current',stable_numerics=True)
    ra=a.run(x,y,8,torch.tensor([2,7]),trace=True);rb=b.run(x,y,8,torch.tensor([2,7]),trace=True)
    for k in ('trace','belief_trace','sampled_policy','belief_policy'):
        torch.testing.assert_close(ra[k],rb[k],atol=2e-6,rtol=2e-5)
    assert all(bool((v==0).all()) for pair in a.previous for v in pair)
