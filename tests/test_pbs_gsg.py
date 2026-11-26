import pytest
import torch
from scripts.pbs_gsg_search import edge_count,GSGEngine,GSGSearch,GSGTree,select_growth
from scripts.pbs_rectangular_search import PublicTree,RectEngine
from tests.test_pbs_block_response_service import small_search


def test_edge_formula_including_forced_calls():
    for k in range(3,10):
        for last in (-1,0,k-2):
            for depth in (2,4,6):
                tr=PublicTree(k,last,0,'cpu',depth)
                assert tr.e==edge_count(k-last-1,depth,last<0)
    assert edge_count(69,4,True)==1024235
    assert edge_count(69,6,True)==154617246


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_streaming_keeps_private_iterate_and_belief_exact(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('No CUDA')
    s=small_search();d,t=s.d.to(device).double(),s.t.to(device).double()
    tr=PublicTree(t.shape[-1],-1,0,device,4)
    x=d.new_tensor([[.2,.3,.5]]);y=d.new_tensor([[.5,.1,.4]])
    a=RectEngine(tr,d,t,graph=device=='cuda').run(x,y,12,trace=True)
    compact=GSGTree(t.shape[-1],-1,0,device,4)
    b={};engine=GSGEngine(compact,d,t,graph=device=='cuda')
    engine.stream(x,y,12,{i:None for i in (1,3,9,12)},
        lambda it,ids,p,q:b.update({it:(tuple(z.clone() for z in p),tuple(z.clone() for z in q))}))
    for it,(p,q) in b.items():
        for seat in (0,1):
            torch.testing.assert_close(p[seat],a['trace'][it-1][seat],atol=1e-12,rtol=1e-12)
            torch.testing.assert_close(q[seat],a['belief_trace'][it-1][seat],atol=1e-12,rtol=1e-12)


def test_opening_growth_retains_actions_and_respects_relative_budget():
    s=small_search();x=torch.ones(1,3)/3
    g=GSGSearch(s.d,s.t,selection_updates=4,graph=False,terminal_cutoff=0)
    e,a,b,m,z=g.prepare(-1,0,x,x)
    assert z['base_edges']<=z['edges']<=2*z['base_edges']
    assert z['discarded_mass']==[0.]
    assert z['depth']>=6
    for node in range(e.tree.n):
        n=int(e.tree.degrees[node]);off=int(e.tree.offsets[node]);last=int(e.tree.lasts[node])
        if n:assert e.tree.column[off:off+n].tolist()==([] if last<0 else [0])+list(range(last+2,e.tree.k+1))
    # Final reset removes all preliminary-solve averaging and regret state.
    e.reset(a,b)
    assert all(torch.count_nonzero(v)==0 for v in e.reg+e.sums)
