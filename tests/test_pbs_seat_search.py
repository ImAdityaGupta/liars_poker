import torch
from scripts.pbs18_core import game18
from scripts.pbs_fixed_seat import SeatValue,LeafService
from scripts.pbs_seat_search import SeatEngine,AvgEngine,SeatSearch
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_two_action import TwoActionEngine
from scripts.pbs_adaptive_seat import DeepEngine


def fixture():
    torch.manual_seed(3);torch.set_num_threads(1)
    d,t,c=game18();net=SeatValue(d,t,c,width=32).eval()
    x=torch.rand(2,len(d));y=torch.rand_like(x);x/=x.sum(1,keepdim=True);y/=y.sum(1,keepdim=True)
    return d,t,net,x,y


@torch.no_grad()
def test_global_features_and_fresh_calls():
    d,t,net,x,y=fixture();last=torch.tensor([8,9]);actor=torch.tensor([0,1])
    f,xx,yy,swap=net.features(last,x,y,actor)
    torch.testing.assert_close(xx,x);torch.testing.assert_close(yy,y);assert not swap.any()
    assert f.shape[1]==net.k+1+2+4*net.h+2*net.hand_summary.shape[1]+2*net.h
    for a in (0,1):
        service=LeafService(net,last,a)
        direct=net.counterfactual(last,x,y,a);got=service(x,y)
        for p,q in zip(direct,got):torch.testing.assert_close(p,q,atol=2e-8,rtol=1e-5)
        # Zero residual: fresh CALL values must change even when cache is reused.
        y2=y.flip(1)
        got=service(x,y2,refresh=False);expected=net.counterfactual(last,x,y2,a)
        for p,q in zip(got,expected):torch.testing.assert_close(p,q,atol=2e-8,rtol=1e-5)


@torch.no_grad()
def test_current_engine_matches_uncached():
    d,t,net,x,y=fixture()
    for a in (0,1):
        tree=SharedMassTree(d,t,11,a,depth=2)
        first=TwoActionEngine(tree,net,2,graph=False).run(x,y,12,trace=True)
        second=SeatEngine(tree,net,2,graph=False,refresh=1).run(x,y,12,trace=True)
        torch.testing.assert_close(first['trace'],second['trace'],atol=2e-5,rtol=2e-4)
        for p,q in zip(first['values'],second['values']):torch.testing.assert_close(p,q,atol=1e-6,rtol=1e-4)


@torch.no_grad()
def test_avg_terminal_parity_and_linear_beliefs():
    d,t,net,x,y=fixture()
    for a in (0,1):
        tree=SharedMassTree(d,t,16,a,depth=2)
        old=TwoActionEngine(tree,net,2,graph=False)
        old.x.copy_(x);old.y.copy_(y);old.reset();profiles=[]
        for _ in range(12):profiles.append(old.pack(old.p0,old.p1));old.step()
        new=AvgEngine(tree,net,2,graph=False,refresh=1).run(x,y,12,trace=True)
        torch.testing.assert_close(new['trace'],torch.cat(profiles),atol=1e-6,rtol=1e-4)
        trace=new['trace'].reshape(12,2,tree.e,tree.h)
        weights=torch.arange(1,13)[:,None,None,None]
        expected=(trace*weights).cumsum(0)/weights.cumsum(0)
        torch.testing.assert_close(new['belief_trace'].reshape_as(trace),expected,atol=1e-6,rtol=1e-4)
        assert max(float(v.abs().max()) for v in new['values'])<=1.00001


@torch.no_grad()
def test_avg_fixed_leaf_telescoping():
    d,t,net,x,y=fixture();tree=SharedMassTree(d,t,11,0,depth=2)
    # Exact CALL as the frozen continuation is linear in opponent reach.
    # Therefore corrected average leaves equal current-profile leaves.
    standard=TwoActionEngine(tree,net,2,graph=False);standard.x.copy_(x);standard.y.copy_(y);standard.reset()
    profiles=[]
    for _ in range(20):profiles.append(standard.pack(standard.p0,standard.p1));standard.step()
    avg=AvgEngine(tree,net,2,graph=False,refresh=1).run(x,y,20,trace=True)
    torch.testing.assert_close(avg['trace'],torch.cat(profiles),atol=3e-4,rtol=2e-3)


@torch.no_grad()
def test_deep_matches_generic_terminal():
    d,t,net,x,y=fixture();tree=SharedMassTree(d,t,13,0,depth=4,shared_calls=True)
    expected=tree.solve(x,y,updates=12,graph=False,sample_iterations=[12,12],evaluate_result=False,return_iterate_values=True)
    actual=DeepEngine(tree,net,2,values=True).run(x,y,12)
    # Compare against independent exact Tree implementation.
    for p,q in zip(expected['values'],actual['values']):torch.testing.assert_close(p,q,atol=1e-6,rtol=2e-4)
