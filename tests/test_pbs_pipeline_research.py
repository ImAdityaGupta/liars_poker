import pytest
import torch
from scripts.pbs18_core import game18
from scripts.pbs_pipeline_research import ResearchValue, measurements


@pytest.mark.parametrize('variant',['base','sqrt','marginal','call','all'])
@pytest.mark.parametrize('head',['bounded','smooth','residual'])
@torch.no_grad()
def test_features_counterfactual_orientation_and_bounds(variant,head):
    if head=='residual' and variant not in ('call','all'):pytest.skip('Residual needs CALL inputs')
    d,t,c=(v.double() for v in game18())
    net=ResearchValue(d,t,c,variant,width=24,head=head).double().eval()
    x,y=torch.rand(5,len(d),dtype=d.dtype),torch.rand(5,len(d),dtype=d.dtype)
    last=torch.tensor([-1,2,8,14,16])
    for actor in (0,1):
        pred=net.nonterminal(last,x,y,actor)
        cf=net.counterfactual(last,x,y,actor)
        for s,mass in enumerate((y@d.T,x@d)):
            torch.testing.assert_close(cf[s],pred[s]*mass,atol=1e-12,rtol=1e-11)
        swapped=net.nonterminal(last,y,x,1-actor)
        for p,q in zip(pred,swapped[::-1]):torch.testing.assert_close(p,q)
        m=net.marginals(x/x.sum(1,keepdim=True),y/y.sum(1,keepdim=True))
        assert max(float(v.abs().max()) for v in pred)<=1+1e-12
        torch.testing.assert_close(sum((p*w).sum(1) for p,w in zip(pred,m)),torch.zeros(5,dtype=d.dtype),atol=1e-12,rtol=0)


@torch.no_grad()
def test_call_features_and_audit_signs_use_acting_seat():
    d,t,c=(v.double() for v in game18())
    net=ResearchValue(d,t,c,'call',width=24).double().eval()
    x,y=torch.rand(2,len(d),dtype=d.dtype),torch.rand(2,len(d),dtype=d.dtype)
    x/=x.sum(1,keepdim=True);y/=y.sum(1,keepdim=True)
    last=torch.tensor([8,8]);actor=torch.tensor([0,1])
    f,xx,yy,swap=net.features(last,x,y,actor)
    a,b=f[:,-2*len(d):].chunk(2,dim=1)
    v0,v1=torch.where(swap,b,a),torch.where(swap,a,b)
    data=dict(last=last,actor=actor,x=x,y=y,v0=v0,v1=v1,count=torch.ones(2))
    measured=measurements(net,data)
    torch.testing.assert_close(measured['label_call_violation'],torch.zeros(2,dtype=d.dtype),atol=1e-12,rtol=0)
    torch.testing.assert_close(measured['label_zero_sum'],torch.zeros(2,dtype=d.dtype),atol=1e-12,rtol=0)


@torch.no_grad()
def test_residual_initialization_is_exact_call_without_restricting_residual():
    d,t,c=(v.double() for v in game18())
    net=ResearchValue(d,t,c,'call',width=24,head='residual').double().eval()
    x=torch.rand(3,len(d),dtype=d.dtype);y=torch.rand_like(x)
    last=torch.tensor([-1,8,16]);actors=torch.tensor([0,1,0])
    f,xx,yy,swap=net.features(last,x,y,actors);call=f[:,-2*len(d):].chunk(2,1)
    pred=net.nonterminal(last,x,y,actors)
    for av,bv in zip(pred,(torch.where(swap,call[1],call[0]),torch.where(swap,call[0],call[1]))):
        torch.testing.assert_close(av,bv,atol=1e-12,rtol=1e-12)


@torch.no_grad()
def test_new_inputs_can_preserve_existing_policy_value_function_exactly():
    from scripts.pbs55_bounded_value import BoundedCompactValue
    d,t,c=(v.double() for v in game18())
    old=BoundedCompactValue(d,t,c,width=24).double().eval()
    new=ResearchValue(d,t,c,'all',width=24).double().eval()
    new.initialize_from_compact(old.state_dict())
    x=torch.rand(6,len(d),dtype=d.dtype);y=torch.rand_like(x)
    last=torch.tensor([-1,1,5,9,14,16]);actor=torch.tensor([0,1,1,0,0,1])
    for av,bv in zip(old(last,x,y,actor),new(last,x,y,actor)):
        torch.testing.assert_close(av,bv,atol=1e-12,rtol=1e-12)


@torch.no_grad()
def test_feature_query_capture_does_not_change_values_policy_or_rng():
    from scripts.pbs_compact_runtime import SharedMassTree
    from scripts.pbs_pipeline_runtime import ResearchRefreshEngine,ResearchQueryEngine
    from scripts.pbs55_query_learning import QueryCapture
    d,t,c=(v.double() for v in game18())
    net=ResearchValue(d,t,c,'all',width=24,head='residual').double().eval()
    tree=SharedMassTree(d,t,8,0,depth=2);tree.uniform=tree.uniform.double()
    capture=QueryCapture('cpu',1109)
    base=ResearchRefreshEngine(tree,net,2,graph=False,refresh=4)
    query=ResearchQueryEngine(tree,net,2,graph=False,refresh=4,capture=capture)
    x=torch.rand(2,len(d),dtype=d.dtype);x/=x.sum(1,keepdim=True)
    y=torch.rand_like(x);y/=y.sum(1,keepdim=True)
    before=torch.get_rng_state()
    a,b=base.run(x,y,32,trace=True),query.run(x,y,32,trace=True)
    assert torch.equal(before,torch.get_rng_state()) and capture.finish() is not None
    for key in ('sampled_policy','trace'):torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
    for av,bv in zip(a['values'],b['values']):torch.testing.assert_close(av,bv,rtol=0,atol=0)


@pytest.mark.parametrize('variant',['call','all'])
@pytest.mark.parametrize('actor',[0,1])
@pytest.mark.parametrize('layout',['padded','grouped'])
@torch.no_grad()
def test_grouped_runtime_matches_plain_network_and_fresh_solver(variant,actor,layout):
    from scripts.pbs_compact_runtime import SharedMassTree
    from scripts.pbs_pipeline_runtime import ResearchRefreshEngine
    from scripts.pbs_two_action import TwoActionEngine
    d,t,c=(v.double() for v in game18())
    net=ResearchValue(d,t,c,variant,width=24).double().eval()
    tree=SharedMassTree(d,t,8,actor,depth=2);tree.uniform=tree.uniform.double()
    old=TwoActionEngine(tree,net,2,graph=False)
    new=ResearchRefreshEngine(tree,net,2,graph=False,refresh=1,call_layout=layout)
    x,y=torch.rand(2,len(d),dtype=d.dtype),torch.rand(2,len(d),dtype=d.dtype)
    x/=x.sum(1,keepdim=True);y/=y.sum(1,keepdim=True)
    raw=(torch.rand(len(new.leaf_last),len(d),dtype=d.dtype),torch.rand(len(new.leaf_last),len(d),dtype=d.dtype))
    for av,bv in zip(new.leaf_values(raw,None),net.counterfactual(new.leaf_last,*raw,actor)):
        torch.testing.assert_close(av,bv,atol=1e-12,rtol=1e-11)
    a,b=old.run(x,y,24,trace=True),new.run(x,y,24,trace=True)
    torch.testing.assert_close(a['trace'],b['trace'],atol=1e-8,rtol=1e-8)
    for av,bv in zip(a['values'],b['values']):torch.testing.assert_close(av,bv,atol=1e-9,rtol=1e-9)


@pytest.mark.parametrize('actor',[0,1])
@torch.no_grad()
def test_sibling_mass_reuse_matches_dense_with_zero_reaches(actor):
    from scripts.pbs_compact_runtime import SharedMassTree
    from scripts.pbs_pipeline_runtime import ResearchRefreshEngine
    d,t,c=(v.double() for v in game18())
    net=ResearchValue(d,t,c,'all',width=24).double().eval()
    tree=SharedMassTree(d,t,8,actor,depth=2);tree.uniform=tree.uniform.double()
    dense=ResearchRefreshEngine(tree,net,2,graph=False,refresh=4)
    sparse=ResearchRefreshEngine(tree,net,2,graph=False,refresh=4,mass_layout='siblings')
    x=torch.rand(2,len(d),dtype=d.dtype);y=torch.rand_like(x)
    x[:,::2]=0;y[:,1::3]=0;x/=x.sum(1,keepdim=True);y/=y.sum(1,keepdim=True)
    for engine in (dense,sparse):
        engine.x.copy_(x);engine.y.copy_(y);engine.reset()
        engine.p0[:,3]=0;engine.p0/=engine.p0.sum(1,keepdim=True)
    a,b=dense.backup(),sparse.backup()
    for av,bv in zip(a[:2],b[:2]):torch.testing.assert_close(av,bv,atol=1e-12,rtol=1e-11)
    a,b=dense.run(x,y,32,trace=True),sparse.run(x,y,32,trace=True)
    torch.testing.assert_close(a['trace'],b['trace'],atol=1e-8,rtol=1e-8)
    for av,bv in zip(a['values'],b['values']):torch.testing.assert_close(av,bv,atol=1e-9,rtol=1e-9)


@pytest.mark.parametrize('actor',[0,1])
@torch.no_grad()
def test_observing_second_half_query_does_not_change_solver(actor):
    from scripts.pbs_compact_runtime import SharedMassTree
    from scripts.pbs_pipeline_runtime import ResearchRefreshEngine
    from scripts.pbs_halfstep_queries import halfstep_policies,second_half_queries
    d,t,c=(v.double() for v in game18())
    net=ResearchValue(d,t,c,'all',width=24).double().eval()
    tree=SharedMassTree(d,t,8,actor,depth=2);tree.uniform=tree.uniform.double()
    base=ResearchRefreshEngine(tree,net,2,graph=False,refresh=4)
    probe=ResearchRefreshEngine(tree,net,2,graph=False,refresh=4)
    generator=torch.Generator().manual_seed(11011);rng=torch.get_rng_state()
    for iteration in range(1,25):
        if (iteration-1)%4==0:
            before=[v.clone() for v in (probe.p0,probe.p1,probe.reg0,probe.reg1)]
            future=halfstep_policies(probe);q=second_half_queries(probe,2,generator)
            assert q is not None
            for av,bv in zip(before,(probe.p0,probe.p1,probe.reg0,probe.reg1)):
                torch.testing.assert_close(av,bv,rtol=0,atol=0)
        base.advance(iteration);probe.advance(iteration)
        for name in ('p0','p1','reg0','reg1','counter'):
            torch.testing.assert_close(getattr(base,name),getattr(probe,name),rtol=0,atol=0)
        for av,bv in zip(base.targets,probe.targets):torch.testing.assert_close(av,bv,rtol=0,atol=0)
    assert torch.equal(rng,torch.get_rng_state())


def test_relabelled_validation_groups_stay_held_out():
    from scripts.pbs55_query_learning import Replay
    replay=Replay(capacity=20,recent=5)
    replay.data=dict(last=torch.arange(6),actor=torch.zeros(6,dtype=torch.long),
        birth=torch.zeros(6,dtype=torch.long),validation=torch.tensor([False,True]*3),
        x=torch.ones(6,2),y=torch.ones(6,2),v0=torch.zeros(6,2),v1=torch.zeros(6,2),count=torch.ones(6))
    before=replay.data['validation'].clone()
    only_train=replay.refresh_candidates(8)
    assert not bool(before[only_train['replay_index']].any())
    mixed=replay.refresh_candidates(8,include_validation=True);ids=mixed['replay_index']
    assert len(ids)==6 and bool(before[ids].any())
    replay.update(ids,{'v0':torch.ones(6,2),'v1':-torch.ones(6,2)},8)
    assert torch.equal(replay.data['validation'],before)
