import pytest
import torch
from scripts.pbs55_query_learning import QueryCapture, QueryEngine, Replay, frontier_queries
from scripts.pbs_leaf_refresh import RefreshEngine
from scripts.pbs55_bounded_value import BoundedCompactValue
from tests.test_pbs_two_action import fixture


@pytest.mark.parametrize('actor',[0,1])
@torch.no_grad()
def test_query_capture_preserves_solver_and_global_rng(actor):
    tree,old,_=fixture(8,actor,3)
    net=BoundedCompactValue(tree.d,tree.t,old.counts,width=24).double()
    capture=QueryCapture('cpu',33)
    plain=RefreshEngine(tree,net,3,graph=False,refresh=4)
    queried=QueryEngine(tree,net,3,graph=False,refresh=4,capture=capture)
    x=torch.rand(2,tree.h,dtype=torch.double);y=torch.rand_like(x)
    draws=torch.tensor([7,29]);state=torch.get_rng_state()
    a=plain.run(x,y,32,draws,trace=True)
    b=queried.run(x,y,32,draws,trace=True)
    assert torch.equal(state,torch.get_rng_state())
    for key in ('sampled_policy','trace'):torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
    for av,bv in zip(a['values'],b['values']):torch.testing.assert_close(av,bv,rtol=0,atol=0)
    q=capture.finish();assert q is not None and len(q['last'])<=8
    assert bool((q['last']>tree.last+1).all()) and bool((q['last']<tree.k-1).all())
    assert bool((q['actor']==actor).all())
    for k in ('x','y'):torch.testing.assert_close(q[k].sum(1),torch.ones(len(q[k]),dtype=torch.double))


@pytest.mark.parametrize('actor',[0,1])
@torch.no_grad()
def test_captured_ranges_are_actual_boundary_query_factors(actor):
    tree,old,_=fixture(8,actor,2)
    net=BoundedCompactValue(tree.d,tree.t,old.counts,width=24).double()
    engine=RefreshEngine(tree,net,2,graph=False,refresh=4)
    engine.x.copy_(torch.rand_like(engine.x));engine.y.copy_(torch.rand_like(engine.y))
    engine.p0.copy_(torch.softmax(torch.randn_like(engine.p0),1))
    engine.p1.copy_(engine.normalize(torch.rand_like(engine.p1),engine.legal1,engine.uniform1,2))
    q=frontier_queries(engine,2,torch.Generator().manual_seed(23))
    policy=engine.pack(engine.p0,engine.p1);reach=tree.reaches(policy,engine.x,engine.y)
    from scripts.pbs18_value_v2 import valid_range
    for j in range(len(q['last'])):
        candidates=(tree.lasts[tree.boundary]==q['last'][j]).nonzero().flatten()
        found=False
        for b in range(2):
            for index in candidates:
                node=tree.boundary[index]
                if torch.allclose(valid_range(reach[0][b,node][None])[0],q['x'][j]) and torch.allclose(valid_range(reach[1][b,node][None])[0],q['y'][j]):found=True
        assert found


def sample(n,offset=0):
    generator=torch.Generator().manual_seed(70+offset)
    x=torch.rand(n,8,generator=generator);x/=x.sum(1,keepdim=True)
    y=torch.rand(n,8,generator=generator);y/=y.sum(1,keepdim=True)
    return dict(last=torch.arange(n)%14,actor=torch.zeros(n,dtype=torch.long),x=x,y=y,
                v0=torch.zeros_like(x),v1=torch.zeros_like(y),count=torch.ones(n))


def test_replay_cap_preserves_recent_and_persistent_group_holdout():
    replay=Replay(capacity=40,recent=20)
    for i in range(1,6):replay.add(sample(15,i),i,0)
    assert len(replay.data['last'])==40
    assert int((replay.data['birth']==5).sum())==15
    from scripts.pbs18_block_learning import split_mask
    assert torch.equal(replay.data['validation'],split_mask(replay.data))
    w=replay.weights(5);assert float(w.sum())==pytest.approx(1.)
    assert float(w[replay.data['birth']==5].sum())==pytest.approx(1/3)
    copy=Replay(capacity=40,recent=20);copy.load_state_dict(replay.state_dict())
    replay.add(sample(8,9),6,1);copy.add(sample(8,9),6,1)
    for k in replay.data:assert torch.equal(replay.data[k],copy.data[k])


def test_zero_mass_frontier_does_not_invent_reached_samples():
    tree,old,_=fixture(8,0,1)
    net=BoundedCompactValue(tree.d,tree.t,old.counts,width=24).double()
    engine=RefreshEngine(tree,net,1,graph=False,refresh=4)
    engine.p0.zero_();engine.p0[:,0]=1
    q=frontier_queries(engine,1,torch.Generator().manual_seed(9))
    assert q is not None and bool((q['query_kind']==0).all())
