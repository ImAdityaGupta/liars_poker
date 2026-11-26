import torch
import numpy as np
from scripts.pbs18_core import game18
from scripts.pbs_fixed_seat import SeatValue
from scripts.pbs_broad_avg import BroadSearch,BroadAvgEngine
from scripts.pbs_seat_search import SeatSearch
from scripts.analyze_pbs_opening_policies import extract_search


@torch.no_grad()
def test_opening_average_is_exact_linear_private_iterate_mixture():
    torch.set_num_threads(1);torch.manual_seed(431)
    d,t,c=game18();t=t[:,:,:6];net=SeatValue(d,t,c,width=32).eval()
    root=d.new_full((1,len(d)),1/len(d));updates=11
    for search in (BroadSearch(d,t,net,opening_updates=updates,deep_graph=False),
                   SeatSearch(d,t,net,method='average',batches=(1,1,1))):
        tree=search.tree(-1,0);edges=tree.levels[0]['edges']
        trace=search.solve(-1,0,root,root,updates,trace=True,values=False)['trace']
        if trace.ndim==4:trace=trace[:,0]
        w=torch.arange(1,updates+1).float();expected=(trace[:,edges]*w[:,None,None]).sum(0)/w.sum()
        actual,_=extract_search(search,updates)
        np.testing.assert_allclose(actual,expected.T.numpy(),atol=3e-6,rtol=3e-5)


@torch.no_grad()
def test_opening_telemetry_reuses_solve_and_preserves_callbacks_and_rng():
    from scripts.pbs_opening_telemetry import observe_opening
    torch.set_num_threads(1);torch.manual_seed(731)
    d,t,c=game18();t=t[:,:,:6];net=SeatValue(d,t,c,width=32).eval()
    updates=11;draws=torch.tensor([2,7,7])  # no real trajectory requests final iterate
    search=BroadSearch(d,t,net,opening_updates=updates,deep_graph=False)
    expected,_=extract_search(search,updates)
    baseline=[];observed=[];saved=[]
    before=torch.get_rng_state().clone()
    search.stream_opening(draws,updates,lambda ids,p,b:baseline.append((ids.clone(),p.clone(),b.clone())))
    observe_opening(search,lambda p,n:saved.append((p,n)))
    search.stream_opening(draws,updates,lambda ids,p,b:observed.append((ids.clone(),p.clone(),b.clone())))
    assert torch.equal(before,torch.get_rng_state())
    assert len(saved)==1 and saved[0][1]==updates
    np.testing.assert_allclose(saved[0][0],expected,atol=3e-6,rtol=3e-5)
    assert len(baseline)==len(observed)
    for left,right in zip(baseline,observed):
        for a,b in zip(left,right):torch.testing.assert_close(a,b,rtol=0,atol=0)
