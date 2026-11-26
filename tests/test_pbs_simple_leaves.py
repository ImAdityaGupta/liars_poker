import torch
from scripts.pbs_simple_leaf_search import HalfStencil, SimpleLeafEngine
from scripts.pbs_half_call_baseline import grouped_best_action_then_call, HalfCallValue
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs18_value_v2 import valid_range


def test_vectorized_half_matches_explicit_profile_rectangular():
    torch.manual_seed(81)
    d=torch.rand(3,4,dtype=torch.float64);d[0,2]=0;d/=d.sum()
    call=(1-2*(torch.rand(6,3,4)>.5).double())*d
    x=valid_range(torch.rand(5,3,dtype=d.dtype));y=valid_range(torch.rand(5,4,dtype=d.dtype))
    x[1]=x.new_tensor([1,0,0]);y[2]=y.new_tensor([0,1,0,0])
    last=torch.tensor([0,1,2,4,5])
    for actor in (0,1):
        v=HalfStencil(d,call,last,actor)(x,y)
        one=grouped_best_action_then_call(d,call,last,x,y,actor)
        u=call[last]*(1-2*actor)
        cv=((u@y[:,:,None]).squeeze(-1)/(y@d.T).clamp_min(1e-30),
            -(x[:,None]@u).squeeze(1)/(x@d).clamp_min(1e-30))
        for s in (0,1):torch.testing.assert_close(v[s],.5*(cv[s]+one[s]),atol=1e-12,rtol=1e-12)


def tiny():
    torch.manual_seed(31);torch.set_num_threads(1)
    d=torch.rand(3,3);d=(d+d.T)/2;d/=d.sum()
    t=(torch.rand(3,3,5)>.5).float();t=torch.maximum(t,t.transpose(0,1))
    c=torch.tensor([[2,1,1,1,0,0],[0,2,1,1,1,0],[1,0,2,1,0,1]]).float()
    return d,t,c


def restricted_evaluate(tree, p, x, y, call):
    r=tree.reaches(p,x,y);ids=tree.boundary
    u=call[tree.lasts[ids]]*(1-2*((tree.actor+tree.depth)%2))
    leaf=(torch.einsum('lij,blj->bli',u,r[1][:,ids]),-torch.einsum('bli,lij->blj',r[0][:,ids],u))
    v,_=tree.backup(p,r,leaf_values=leaf)
    return tuple(v[s][:,0]/m.clamp_min(1e-30) for s,m in enumerate((y@tree.d.T,x@tree.d)))


def test_restricted_cfr_values_and_best_response_gap():
    d,t,c=tiny();net=HalfCallValue(d,t,c,width=16)
    x=valid_range(torch.rand(2,3));y=valid_range(torch.rand(2,3))
    for actor in (0,1):
        tree=SharedMassTree(d,t,0,actor,depth=2)
        engine=SimpleLeafEngine(tree,net,2,mode='call',graph=False)
        result=engine.run(x,y,512)
        from scripts.pbs_frozen_shallow import profile_payoffs
        u=profile_payoffs(engine)
        mv=(torch.bmm(u,y[:,:,None]).squeeze(-1)/(y@d.T),-torch.bmm(x[:,None],u).squeeze(1)/(x@d))
        for s in (0,1):torch.testing.assert_close(result['values'][s],mv[s],atol=2e-6,rtol=2e-6)
        p=engine.pack(*engine.averages[0]);v=restricted_evaluate(tree,p,x,y,net.call_payoff)
        for s in (0,1):torch.testing.assert_close(result['values'][s],v[s],atol=2e-6,rtol=2e-6)
        from scripts.pbs_simple_leaf_search import restricted_gap
        gap=restricted_gap(engine)
        assert bool((gap>=-1e-6).all()) and float(gap.max())<.005,gap


def test_frozen_profile_matrix_matches_tree_at_new_beliefs():
    from scripts.pbs_frozen_shallow import profile_payoff,matrix_values
    d,t,c=tiny();net=HalfCallValue(d,t,c,width=16)
    uniform=d.new_full((1,len(d)),1/len(d))
    x=valid_range(torch.rand(7,3));y=valid_range(torch.rand(7,3))
    x[0]=x.new_tensor([1,0,0]);y[1]=y.new_tensor([0,1,0])
    for actor in (0,1):
        tree=SharedMassTree(d,t,0,actor,depth=2)
        engine=SimpleLeafEngine(tree,net,1,mode='call',graph=False)
        engine.run(uniform,uniform,64)
        u=profile_payoff(engine);bank=d.new_zeros((2,5,3,3));bank[actor,0]=u
        p=engine.pack(*engine.averages[0]).expand(7,-1,-1)
        expected=restricted_evaluate(tree,p,x,y,net.call_payoff)
        actual=matrix_values(d,bank,torch.zeros(7,dtype=torch.long),x,y,actor)
        for seat in (0,1):torch.testing.assert_close(actual[seat],expected[seat],atol=1e-6,rtol=1e-6)
        assert bool((u.abs()<=d+1e-7).all())


def test_cross_profile_payoffs_and_bayesian_menu():
    from scripts.pbs_shallow_menu import cross_profile_payoff,ShallowMenuEngine
    d,t,c=tiny();net=HalfCallValue(d,t,c,width=16)
    x=valid_range(torch.rand(2,3));y=valid_range(torch.rand(2,3))
    for actor in (0,1):
        tree=SharedMassTree(d,t,0,actor,depth=2)
        e=SimpleLeafEngine(tree,net,2,mode='call',graph=False);e.run(x,y,64)
        matrix=cross_profile_payoff(e);cross=matrix.reshape(3,2,3,2)
        with_call=cross_profile_payoff(e,include_call=True).reshape(3,3,3,3)
        torch.testing.assert_close(with_call[:,:2,:,:2],cross)
        torch.testing.assert_close(with_call[:,2,:,:],e.call[:,:,None].expand(3,3,3))
        for i in (0,1):
            for j in (0,1):
                p=e.pack(e.averages[0][0][i:i+1],e.averages[0][1][j:j+1]).expand(2,-1,-1)
                vv=restricted_evaluate(tree,p,x,y,net.call_payoff)
                u=cross[:,i,:,j] if actor==0 else -cross[:,i,:,j].T
                got=(y@u.T)/(y@d.T)
                torch.testing.assert_close(got,vv[0],atol=2e-6,rtol=2e-6)
        small=ShallowMenuEngine(d,matrix,2,2,actor=actor,graph=False).run(x,y,512)
        assert bool((small['gap']>=-1e-6).all()) and float(small['gap'].max())<.005
    # Independent analytic zero-sum 2x2 equilibrium: value -1/7.
    d=torch.ones(1,1);a=torch.tensor([[1.,-1.],[-1.,.5]])
    v=ShallowMenuEngine(d,a,2,1,graph=False).run(d,d,1024)
    assert abs(float(v['values'][0][0,0])+1/7)<.005
    assert float(v['gap'][0])<.005


def test_fixed_matrix_leaf_solver_matches_generic_policy_evaluation():
    d,t,c=tiny();net=HalfCallValue(d,t,c,width=16)
    net.frozen_payoff=torch.rand(2,5,3,3)*d[None,None]
    net.frozen_payoff[:,-1]=torch.stack((net.call_payoff[-1],-net.call_payoff[-1]))
    x=valid_range(torch.rand(2,3));y=valid_range(torch.rand(2,3))
    for actor in (0,1):
        tr=SharedMassTree(d,t,0,actor,depth=2)
        e=SimpleLeafEngine(tr,net,2,mode='fixed',graph=False)
        result=e.run(x,y,64);p=e.pack(*e.averages[0]);reach=tr.reaches(p,x,y)
        u=net.frozen_payoff[actor,tr.lasts[tr.boundary]]
        leaf=(torch.einsum('lij,blj->bli',u,reach[1][:,tr.boundary]),-torch.einsum('bli,lij->blj',reach[0][:,tr.boundary],u))
        values,_=tr.backup(p,reach,leaf_values=leaf)
        for seat,mass in enumerate((y@d.T,x@d)):
            torch.testing.assert_close(result['values'][seat],values[seat][:,0]/mass,atol=1e-6,rtol=1e-6)


def test_half_serving_and_learned_serving_use_fresh_baseline():
    d,t,c=tiny();net=HalfCallValue(d,t,c,width=16)
    with torch.no_grad():net.trunk[-1].weight.normal_(0,.03)
    for actor in (0,1):
        tree=SharedMassTree(d,t,0,actor,depth=2)
        for mode in ('half','learned'):
            e=SimpleLeafEngine(tree,net,2,mode=mode,graph=False)
            x=torch.rand(len(e.leaf_last),3);y=torch.rand_like(x)
            got=e.direct_values((x,y),0)
            if mode=='learned':v=net(e.leaf_last,x,y,actor)
            else:
                one=grouped_best_action_then_call(d,net.call_payoff,e.leaf_last,x,y,actor)
                cv=net.call_values(e.leaf_last,valid_range(x),valid_range(y),actor)
                v=tuple(.5*(cv[s]+one[s]) for s in (0,1))
            for s,m in enumerate((y@d.T,x@d)):
                torch.testing.assert_close(got[s],v[s]*m,atol=2e-6,rtol=2e-6)


def test_vectorized_features_match_reference():
    from scripts.pbs_deterministic_features import action_envelope
    torch.manual_seed(4);d=torch.rand(3,4);call=(1-2*(torch.rand(6,3,4)>.5).float())*d
    categories=torch.arange(6);last=torch.tensor([0,2,5]);x=valid_range(torch.rand(3,3));y=valid_range(torch.rand(3,4))
    for actor in (0,1):
        fast=HalfStencil(d,call,last,actor,categories)(x,y)[2]
        slow=torch.cat([action_envelope(d,call,int(last[i]),x[i:i+1],y[i:i+1],actor,categories) for i in range(3)])
        torch.testing.assert_close(fast,slow,atol=1e-6,rtol=1e-6)


def test_deep_leaf_service_matches_model_both_seats():
    from scripts.pbs_simple_leaf_search import SimplePersistentLeaf
    from scripts.pbs_deterministic_features import ActionFeatureValue
    d,t,c=tiny();last=torch.tensor([0,2,2,3,4]);x=torch.rand(5,3);y=torch.rand(5,3)
    for Model in (HalfCallValue,ActionFeatureValue):
        net=Model(d,t,c,width=16)
        with torch.no_grad():net.trunk[-1].weight.normal_(0,.03)
        for actor in (0,1):
            service=SimplePersistentLeaf(net,last,actor,chunk=2)
            got=service(x,y);v=net(last,x,y,actor)
            for s,mass in enumerate((y@d.T,x@d)):
                torch.testing.assert_close(got[s],v[s]*mass,atol=2e-6,rtol=2e-6)


def test_forced_final_call_does_not_construct_empty_reply_solver():
    from scripts.pbs_simple_leaf_search import SimpleLeafSearch
    d,t,c=tiny();net=HalfCallValue(d,t,c,width=16)
    x=valid_range(torch.rand(2,3));y=valid_range(torch.rand(2,3))
    for actor in (0,1):
        search=SimpleLeafSearch(d,t,net,mode='call')
        r=search.solve(4,actor,x,y,128,trace=True,trace_draws=[3,9])
        assert r['trace'].shape[0]==4 and not search.engines
        assert bool((r['sampled_policy']==1).all())
        v=net.call_values(torch.full((2,),4),x,y,actor)
        for s in (0,1):torch.testing.assert_close(r['values'][s],v[s],atol=2e-6,rtol=2e-6)
