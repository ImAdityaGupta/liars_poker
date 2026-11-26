import pytest
import torch
from scripts.pbs_half_direct_fast import SeatHalfLeaf,SeatHalfEngine
from scripts.pbs_simple_leaf_search import SimplePersistentLeaf
from scripts.pbs_current_half_learning import CurrentHalfBroadEngine
from scripts.pbs_selective_frontier import SelectiveFrontierTree
from tests.test_pbs_block_response_service import small_search


@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('actor',[0,1])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
def test_needed_values_and_complete_iterates_agree(device,actor,dtype):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('No local CUDA')
    s=small_search();d,t,net=s.d.to(device=device,dtype=dtype),s.t.to(device=device,dtype=dtype),s.net.to(device=device,dtype=dtype);net.zero_residual=True
    last=torch.tensor([1,1,2,5],device=device)
    x=torch.rand(4,3,device=device,dtype=dtype);y=torch.rand(4,3,device=device,dtype=dtype)
    x[0]=0;y[1]=0;x[2,0]=0
    old=SimplePersistentLeaf(net,last,actor,learned=False)
    new=SeatHalfLeaf(net,last,actor)
    expected=old(x,y)
    for need in (None,0,1):
        actual=new.only(x,y,need)
        for seat in (0,1):
            if need is None or need==seat:torch.testing.assert_close(actual[seat],expected[seat],atol=0,rtol=0)
    tree=SelectiveFrontierTree(d,t,0,actor,extensions=[3,5,9])
    x=torch.tensor([[.2,.3,.5]],device=device,dtype=dtype);y=torch.tensor([[.4,.1,.5]],device=device,dtype=dtype)
    results=[]
    for cls in (CurrentHalfBroadEngine,SeatHalfEngine):
        engine=cls(tree,net,1,refresh=4,graph=device=='cuda',stable_numerics=True)
        results.append(engine.run(x,y,32,torch.tensor([19],device=device),values=True))
    for key in ('sampled_policy','belief_policy'):
        tolerance=2e-12 if dtype==torch.float64 else 2e-6
        torch.testing.assert_close(results[0][key],results[1][key],atol=tolerance,rtol=tolerance)
    for seat in (0,1):torch.testing.assert_close(results[0]['values'][seat],results[1]['values'][seat],atol=tolerance,rtol=tolerance)
