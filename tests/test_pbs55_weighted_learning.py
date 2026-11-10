import torch
from scripts.pbs55_weighted_learning import hand_weights
from tests.test_pbs_two_action import fixture
from scripts.pbs18_core import Tree
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs55_mixed_collection import BatchedSearch
from scripts.pbs55_bounded_value import bounded_heads,BoundedCompactValue


def test_weights_are_posterior_with_deviation_coverage():
    d=torch.tensor([[.1,.2,0.],[.2,0.,.1],[0.,.1,.3]],dtype=torch.double)
    x=torch.tensor([[1.,0.,0.]],dtype=torch.double);y=torch.tensor([[0.,1.,0.]],dtype=torch.double)
    w0,w1=hand_weights(d,x,y,.1)
    torch.testing.assert_close(w0.sum(1),torch.ones(1,dtype=torch.double))
    torch.testing.assert_close(w1.sum(1),torch.ones(1,dtype=torch.double))
    assert w0[0,0]>.9 and w0[0,2]>0 and w0[0,1]==0
    a,b=hand_weights(d.T,y,x,.1)
    torch.testing.assert_close(w0,b);torch.testing.assert_close(w1,a)
    a,b=hand_weights(d,x*.003,y*90,.1)
    torch.testing.assert_close(w0,a);torch.testing.assert_close(w1,b)


@torch.no_grad()
def test_selected_opening_traces_match_full_trace():
    tree,net,engine=fixture(8,0,1)
    x=torch.rand(1,tree.h,dtype=torch.double);y=torch.rand_like(x)
    full=engine.run(x,y,32,trace=True)
    chosen=engine.run(x,y,32,trace=True,trace_draws=[1,7,19,32])
    torch.testing.assert_close(chosen['trace'],full['trace'][torch.tensor([0,6,18,31])],rtol=0,atol=0)
    for a,b in zip(full['values'],chosen['values']):torch.testing.assert_close(a,b,rtol=0,atol=0)


@torch.no_grad()
def test_deeper_shared_backups_match_generic():
    base,net,_=fixture(8,0,1)
    for actor in (0,1):
        for depth in (3,4):
            tree=SharedMassTree(base.d,base.t,8,actor,depth=depth,shared_calls=True)
            ref=Tree(base.d,base.t,8,actor,depth=depth)
            p=tree.normalize_strategy(torch.rand(1,tree.e,tree.h,dtype=torch.double))
            x=torch.rand(1,tree.h,dtype=torch.double);y=torch.rand_like(x)
            a,aq=tree.backup(p,tree.reaches(p,x,y),model=net)
            b,bq=ref.backup(p,ref.reaches(p,x,y),model=net)
            for av,bv in zip(a+aq,b+bq):torch.testing.assert_close(av,bv,rtol=1e-10,atol=1e-13)


@torch.no_grad()
def test_forced_call_skips_search_and_has_exact_values():
    tree,net,engine=fixture(17,0,2)
    x=torch.rand(2,tree.h,dtype=torch.double);y=torch.rand_like(x)
    search=BatchedSearch(tree.d,tree.t,net)
    got=search.solve(17,0,x,y,4096,values=True,trace=True,trace_draws=[1,900,4096])
    expected=engine.run(x,y,8)
    torch.testing.assert_close(got['sampled_policy'],expected['sampled_policy'])
    for a,b in zip(got['values'],expected['values']):torch.testing.assert_close(a,b)
    assert len(got['trace'])==6 and not search.engines


@torch.no_grad()
def test_whole_game_selected_traces_preserve_sampling():
    from scripts.pbs69_claim_order_eval import evaluate_claim_order
    tree,net,_=fixture(-1,0,1)
    class UniformOpponent:
        tag='uniform_test'
        def tensor_probabilities(self,histories,actor):
            rows=[]
            for h in histories:
                last=int(h).bit_length()-1
                p=tree.d.new_zeros((tree.h,tree.k+1))
                p[:,0]=float(last>=0);p[:,last+2:]=1
                rows.append(p/p.sum(-1,keepdim=True))
            return torch.stack(rows)
    old=BatchedSearch(tree.d,tree.t,net,batches=(2,2,2));old.supports_selected_traces=False
    new=BatchedSearch(tree.d,tree.t,net,batches=(2,2,2))
    a=evaluate_claim_order(old,UniformOpponent(),8,lambda **kw:None,updates=8,seed=933,controls=False)
    b=evaluate_claim_order(new,UniformOpponent(),8,lambda **kw:None,updates=8,seed=933,controls=False)
    torch.testing.assert_close(torch.tensor(a['scores']),torch.tensor(b['scores']),rtol=0,atol=0)


def test_bounded_heads_respect_payoffs_and_zero_sum():
    torch.manual_seed(89)
    x,y=torch.softmax(torch.randn(7,20,dtype=torch.double),1),torch.softmax(torch.randn(7,20,dtype=torch.double),1)
    a,b=bounded_heads(torch.randn_like(x)*4,torch.randn_like(y)*4,x,y)
    assert max(float(a.abs().max()),float(b.abs().max()))<=1+1e-14
    torch.testing.assert_close((a*x).sum(1)+(b*y).sum(1),torch.zeros(7,dtype=torch.double),atol=1e-14,rtol=0)
    aa,bb=bounded_heads(a,b,x,y)
    torch.testing.assert_close(a,aa,atol=1e-14,rtol=0);torch.testing.assert_close(b,bb,atol=1e-14,rtol=0)


@torch.no_grad()
def test_bounded_counterfactual_matches_forward():
    tree,original,_=fixture(8,0,1)
    net=BoundedCompactValue(tree.d,tree.t,original.counts,width=24).double()
    x=torch.rand(3,tree.h,dtype=torch.double);y=torch.rand_like(x)
    last=torch.tensor([3,8,14])
    for actor in (0,1):
        v=net(last,x,y,actor);cf=net.counterfactual(last,x,y,actor)
        for s,mass in enumerate((y@tree.d.T,x@tree.d)):
            torch.testing.assert_close(cf[s],v[s]*mass,atol=1e-13,rtol=1e-11)
