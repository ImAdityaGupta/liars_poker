"""Check the optimized engine against the unchanged alternating CFR+ solver."""
import pytest
import torch
from tests.test_pbs_five_search import game
from scripts.pbs_gsg_search import GSGTree
from scripts.pbs_large_choice import LargeChoiceEngine
from scripts.pbs_sog_committed import MemoryChoiceEngine, export_engine
torch.set_num_threads(1)

@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('actor',[0,1])
@pytest.mark.parametrize('protected',[None,0,1])
@torch.no_grad()
def test_updates_and_export(device,actor,protected):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA required')
    torch.manual_seed(92)
    d,t,x,y,net=game(device)
    if device=='cuda':d,t,x,y,net=d.float(),t.float(),x.float(),y.float(),net.float()
    x=x.expand(2,-1).clone();y=y.expand(2,-1).clone()
    x[1,0]=0;x[1]/=x[1].sum();y[1,-1]=0;y[1]/=y[1].sum()
    tree=GSGTree(8,-1,actor,device,2,[3,7+8])
    engines=[]
    for cls in (MemoryChoiceEngine,LargeChoiceEngine):
        e=cls(tree,d,t,2,net=net,graph=False,protected=protected)
        if isinstance(e,LargeChoiceEngine):e.leaf_rows=7
        e.configure(x,y,x.new_full(x.shape,.1) if protected is not None else None)
        engines.append(e)
    for updates in (1,7,56):
        for e in engines:e.advance(updates)
        for name in ('p','reg','sums','choice_p','choice_reg','choice_sum','gadget_p','gadget_reg','gadget_sum'):
            a,b=(getattr(e,name) for e in engines)
            if isinstance(a,list):
                for aa,bb in zip(a,b):torch.testing.assert_close(aa,bb,rtol=3e-4,atol=2e-5)
            else:torch.testing.assert_close(a,b,rtol=3e-4,atol=2e-5)
    # Export/gadget handoff uses the played average and counterfactual BR bounds.
    inspections=[e.inspect() for e in engines]
    for xs,ys in zip(*inspections):
        for aa,bb in zip(xs,ys):torch.testing.assert_close(aa,bb,rtol=3e-4,atol=2e-5)

@torch.no_grad()
def test_graph_parity():
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    torch.manual_seed(12)
    d,t,x,y,net=game('cuda');d,t,x,y,net=d.float(),t.float(),x.float(),y.float(),net.float()
    results=[]
    for graph in (False,True):
        e=LargeChoiceEngine(GSGTree(8,-1,0,'cuda',4),d,t,net=net,graph=graph)
        e.compile(x,y);e.advance(64);e.close()
        results.append([v.clone() for v in (*e.p,*e.reg,*e.sums,e.choice_sum)])
    for a,b in zip(*results):torch.testing.assert_close(a,b,rtol=3e-4,atol=2e-5)

@torch.no_grad()
def test_tensor_contraction_accuracy():
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    from scripts.pbs_large_choice import _matmul,tr
    torch.manual_seed(53)
    for m,k in [(5,3),(97,246),(1024,246)]:
        a=torch.randn(m,k,device='cuda');b=torch.randn(k,k,device='cuda')
        c=torch.empty_like(a)
        _matmul[(tr.cdiv(m,32),tr.cdiv(k,64))](a,b,c,m,k,k,k,1,k,1,num_warps=4,num_stages=2)
        truth=(a.double()@b.double()).float()
        torch.testing.assert_close(c,truth,rtol=3e-5,atol=2e-5)

@torch.no_grad()
def test_bounded_export():
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    from scripts.pbs_large_choice_export import export_large_engine
    torch.manual_seed(4)
    d,t,x,y,net=game('cuda');d,t,x,y,net=d.float(),t.float(),x.float(),y.float(),net.float()
    plans=[]
    for cls,export in [(MemoryChoiceEngine,export_engine),(LargeChoiceEngine,export_large_engine)]:
        e=cls(GSGTree(8,-1,0,'cuda',4),d,t,net=net,graph=False)
        e.configure(x,y);e.advance(64)
        plans.append(export(e,0,dict(updates=64)))
    for field in ('p','bounds'):
        for a,b in zip(getattr(plans[0],field),getattr(plans[1],field)):
            torch.testing.assert_close(a,b,rtol=3e-4,atol=2e-5)

@torch.no_grad()
def test_bounded_selection():
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    import numpy as np
    from scripts.pbs_large_choice_export import frontier_distributions_bounded,release_for_selection
    from scripts.pbs_deviation_allocation import frontier_distributions
    torch.manual_seed(84)
    d,t,x,y,net=game('cuda');d,t,x,y,net=d.float(),t.float(),x.float(),y.float(),net.float()
    e=LargeChoiceEngine(GSGTree(8,-1,0,'cuda',2,[3]),d,t,net=net,graph=False)
    e.configure(x,y);e.advance(16)
    original=frontier_distributions(e)
    old=release_for_selection(e)
    actual=frontier_distributions_bounded(e)
    np.testing.assert_allclose(actual,original,rtol=3e-4,atol=2e-5)
    assert all(z.device.type=='cpu' for z in old.reg)

@torch.no_grad()
def test_single_claim_forced_raise():
    if not torch.cuda.is_available():pytest.skip('CUDA required')
    d,t,x,y,net=game('cuda');d,t,x,y,net=d.float(),t.float(),x.float(),y.float(),net.float()
    results=[]
    for cls in (MemoryChoiceEngine,LargeChoiceEngine):
        e=cls(GSGTree(1,-1,0,'cuda',2),d,t[:,:,:1],net=net,graph=False)
        e.configure(x,y);e.advance(8);results.append(e.inspect())
    for aa,bb in zip(*results):
        for a,b in zip(aa,bb):torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-7)
