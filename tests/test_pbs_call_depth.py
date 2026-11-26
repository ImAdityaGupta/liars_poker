import torch
from scripts.pbs_call_depth import CallTree,CallDepthEngine
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_simple_leaf_search import SimpleLeafEngine
from tests.test_pbs_simple_leaves import tiny,valid_range,restricted_evaluate


def expanded_policy(compressed,full,p):
    result=full.uniform.expand(len(p),-1,-1).clone()
    by_mask={m:i for i,m in enumerate(full.masks)}
    for node,mask in enumerate(compressed.masks):
        dest=by_mask[mask];a=int(compressed.offsets[node]);b=a+int(compressed.degrees[node])
        fa=int(full.offsets[dest]);fb=fa+int(full.degrees[dest])
        assert b-a==fb-fa
        result[:,fa:fb]=p[:,a:b]
    return result


def test_collapsed_payoffs_match_explicit_tree_and_both_seats():
    d,t,c=tiny();net=HalfCallValue(d,t,c,width=16)
    x=valid_range(torch.rand(3,3));y=valid_range(torch.rand(3,3))
    x[0]=torch.tensor([1.,0,0]);y[1]=torch.tensor([0.,1,0])
    for depth in (2,4):
        for actor in (0,1):
            for last in (-1,1,4):
                short=CallTree(d,t,last,actor,depth);full=SharedMassTree(d,t,last,actor,depth=depth,shared_calls=True)
                p=short.normalize_strategy(torch.rand(3,short.e,3))
                fp=expanded_policy(short,full,p)
                expected=restricted_evaluate(full,fp,x,y,net.call_payoff)
                got=short.evaluate(p,x,y)
                for seat in (0,1):torch.testing.assert_close(got['values'][seat],expected[seat],atol=2e-6,rtol=2e-6)
                assert bool((got['gap_percent']>=-1e-4).all())


def test_depth2_iterates_and_beliefs_match_specialized_solver():
    d,t,c=tiny();net=HalfCallValue(d,t,c,width=16)
    x=valid_range(torch.rand(2,3));y=valid_range(torch.rand(2,3));draws=torch.tensor([7,23])
    for actor in (0,1):
        short=CallTree(d,t,0,actor,2);full=SharedMassTree(d,t,0,actor,depth=2,shared_calls=True)
        fast=SimpleLeafEngine(full,net,2,mode='call',graph=False).run(x,y,32,draws=draws)
        e=CallDepthEngine(short,2,graph=False);actual=e.run(x,y,32,draws=draws,values=True)
        for key in ('sampled_policy','belief_policy'):
            torch.testing.assert_close(expanded_policy(short,full,actual[key]),fast[key],atol=2e-4,rtol=2e-4)
        assert float(actual['gap_percent'].max())<1.


def test_linear_own_reach_average_and_sampling():
    d,t,c=tiny();tree=CallTree(d,t,-1,0,4);x=valid_range(torch.rand(1,3));y=valid_range(torch.rand(1,3))
    e=CallDepthEngine(tree,1,graph=False);seen=[]
    e.run(x,y,12,draws=torch.arange(1,13),observer=lambda it,p,b:seen.append((it,p.clone(),b.clone())))
    total=torch.zeros_like(e.p)
    for it,p,b in seen:
        reaches=tree.reaches(p,torch.ones_like(x),torch.ones_like(y))
        own=torch.where(e.actor_mask,reaches[0][:,tree.parent],reaches[1][:,tree.parent])
        total.add_(it*own*p)
        torch.testing.assert_close(tree.normalize_strategy(total),b)


def test_streamed_whole_game_scoring_matches_existing_depth_two():
    from scripts.pbs_call_depth import CallDepthSearch
    from scripts.pbs_simple_leaf_search import SimpleLeafSearch
    from scripts.pbs69_claim_order_eval import evaluate_claim_order
    d,t,c=tiny();h,k=len(d),t.shape[-1]
    class Uniform:
        def tensor_probabilities(self,histories,actor):
            result=d.new_ones((len(histories),h,k+1))
            for i,history in enumerate(histories):
                result[i,:,1:int(history).bit_length()+1]=0
                if not history:result[i,:,0]=0
            return result/result.sum(-1,keepdim=True)
    fast=SimpleLeafSearch(d,t,HalfCallValue(d,t,c,width=16).eval(),mode='call',batches=(4,8,16),adaptive=True)
    new=CallDepthSearch(d,t,depth=2,batches=[(69,8)],graph=False)
    args=dict(opponent=Uniform(),games=32,updates=24,log=lambda **kw:None,seed=151103,controls=False)
    expected=evaluate_claim_order(fast,**args)
    got=evaluate_claim_order(new,**args)
    torch.testing.assert_close(torch.tensor(got['scores']),torch.tensor(expected['scores']),atol=1e-5,rtol=1e-5)


def test_layer_updates_match_unoptimized_cfr_iterates():
    from scripts.pbs_call_depth import LayerCallDepthEngine
    d,t,c=tiny();x=valid_range(torch.rand(3,3));y=valid_range(torch.rand(3,3))
    x[0]=x.new_tensor([1,0,0]);draws=torch.tensor([1,9,64])
    for actor in (0,1):
        tree=CallTree(d,t,-1,actor,4)
        ref=CallDepthEngine(tree,3,graph=False);fast=LayerCallDepthEngine(tree,3,graph=False)
        expected=ref.run(x,y,64,draws);got=fast.run(x,y,64,draws)
        for key in expected:torch.testing.assert_close(got[key],expected[key],atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(fast.reg,ref.reg,atol=1e-10,rtol=1e-6)


def test_completed_cohort_can_be_reused_without_changing_remaining_scores():
    from scripts.pbs_call_depth import CallDepthSearch
    from scripts.pbs69_claim_order_eval import evaluate_claim_order
    d,t,c=tiny();h,k=len(d),t.shape[-1]
    class Uniform:
        def tensor_probabilities(self,histories,actor):
            p=d.new_ones((len(histories),h,k+1))
            for i,v in enumerate(histories):
                p[i,:,1:int(v).bit_length()+1]=0
                if not v:p[i,:,0]=0
            return p/p.sum(-1,keepdim=True)
    kwargs=dict(opponent=Uniform(),games=24,updates=16,log=lambda **kw:None,seed=151103,controls=False,cohort_size=8)
    full=evaluate_claim_order(CallDepthSearch(d,t,depth=4,graph=False),**kwargs)
    replay=evaluate_claim_order(CallDepthSearch(d,t,depth=4,graph=False),**kwargs,resume_scores=[s[:8] for s in full['scores']])
    assert replay['resumed_trajectories_per_seat']==8
    torch.testing.assert_close(torch.tensor(full['scores']),torch.tensor(replay['scores']),rtol=0,atol=0)


def test_independent_control_provider_needs_no_value_network_and_preserves_play():
    from scripts.pbs_call_depth import CallDepthSearch
    from scripts.pbs69_claim_order_eval import evaluate_claim_order
    from scripts.pbs_match_controls import action_correction
    d,t,c=tiny();h,k=len(d),t.shape[-1]
    class Uniform:
        def tensor_probabilities(self,histories,actor):
            p=d.new_ones((len(histories),h,k+1))
            for i,v in enumerate(histories):
                p[i,:,1:int(v).bit_length()+1]=0
                if not v:p[i,:,0]=0
            return p/p.sum(-1,keepdim=True)
    class Provider:
        names=['arbitrary']
        def baselines(self,histories,joint,actual,p,cols,legal,last,actor,seat):
            b=cols.double()[:,:,None]*.13
            # Enumerate action outcomes: correction has exactly zero mean,
            # even though this deliberately poor baseline ignores both hands.
            values=torch.stack([action_correction(p,b,torch.full((len(p),),a)) for a in range(p.shape[1])],1)
            torch.testing.assert_close((p[:,:,None]*values).sum(1),torch.zeros((len(p),1),dtype=torch.float64),atol=1e-12,rtol=0)
            return b
        def stats(self):return dict(kind='unit_test')
    args=dict(opponent=Uniform(),games=32,updates=16,log=lambda **kw:None,seed=151103)
    raw=evaluate_claim_order(CallDepthSearch(d,t,depth=4,graph=False),**args,controls=False)
    scored=evaluate_claim_order(CallDepthSearch(d,t,depth=4,graph=False),**args,control_provider=Provider())
    assert scored['control_names']==['arbitrary']
    assert scored['control_provider_stats']['kind']=='unit_test'
    assert len(scored['controls'][0][0])==1
    torch.testing.assert_close(torch.tensor(raw['scores']),torch.tensor(scored['scores']),atol=0,rtol=0)
