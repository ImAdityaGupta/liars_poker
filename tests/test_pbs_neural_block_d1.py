"""The attacker must integrate the same refresh4 policy used in matches."""
import pytest
import torch
from scripts.pbs18_core import normalize
from scripts.pbs_current_half_learning import CurrentHalfSearch
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_block_response_service import observe_block
from tests.test_pbs_simple_leaves import tiny


@pytest.mark.parametrize('last',[0,3])
def test_neural_refresh4_observations_equal_deployed_trace(last):
    torch.set_num_threads(1);torch.manual_seed(161622)
    d,_,c=tiny();t=(torch.rand(3,3,8)>.5).float();t=torch.maximum(t,t.transpose(0,1))
    net=HalfCallValue(d,t,c,width=16).eval()
    with torch.no_grad():net.trunk[-1].weight.normal_(0,.12);net.trunk[-1].bias.normal_(0,.02)
    net.zero_residual=False
    class Small(CurrentHalfSearch):
        def depth(self,last):return 2 if last<3 else 4
        def batch(self,last,actor):return 2
    search=Small(d,t,net,refresh=4,terminal_cutoff=0,opening_updates=9)
    x,y=normalize(torch.rand(2,3)),normalize(torch.rand(2,3));T=9;draws=torch.tensor([3,7])
    tree=search.tree(last,0)
    result=search.solve(last,0,x,y,T,draws,values=False,trace=True)
    p=result['trace'].reshape(T,2,tree.e,3);b=result['belief_trace'].reshape_as(p)
    reach=tree.reaches(p.reshape(T*2,tree.e,3),torch.ones(T*2,3),torch.ones(T*2,3))
    own=torch.where((tree.actors[tree.parent]==0)[None,:,None],reach[0][:,tree.parent],reach[1][:,tree.parent]).reshape_as(p)
    mean=(p*own*torch.arange(1,T+1)[:,None,None,None]).sum(0)/(T*(T+1)/2)
    got=observe_block(search,last,x,y,T,draws,range(tree.e),range(tree.e),batch=2)
    torch.testing.assert_close(got.mean[got.inverse],mean,atol=2e-7,rtol=2e-6)
    torch.testing.assert_close(got.sampled,p[draws-1,torch.arange(2)],atol=0,rtol=0)
    torch.testing.assert_close(got.belief,b[draws-1,torch.arange(2)],atol=0,rtol=0)


def test_scoring_private_draw_does_not_enter_attacker():
    import numpy as np
    from tests.test_pbs_block_response_service import small_search
    from scripts.pbs_block_response_service import OpeningBank,BlockPopulation,BlockD1
    from scripts.pbs_block_d1_eval import trajectory
    s=small_search();T=5;draws=torch.tensor([1,3,5,2,4])
    full=OpeningBank.build(s,T,draws)
    construction=OpeningBank(full.mean,full.sampled[:3],full.belief[:3],draws[:3],T)
    for seat,hid in ((0,1),(1,0)):
        seen=[]
        for score_index in (3,4):
            attacker=BlockD1(BlockPopulation(s,seat,T,3,seed=452,opening_bank=construction))
            before=attacker.choices([hid]).copy();q=attacker.q[hid].copy()
            trajectory(s,attacker,seat,full.sampled[score_index],full.belief[score_index],693)
            np.testing.assert_array_equal(attacker.choices([hid]),before)
            seen.append((before,q))
        np.testing.assert_array_equal(seen[0][0],seen[1][0])
        np.testing.assert_array_equal(seen[0][1],seen[1][1])
