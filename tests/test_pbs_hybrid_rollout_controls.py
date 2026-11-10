import numpy as np
import torch
from scripts.pbs_hybrid_rollout_controls import sample_action_pairs,HybridRolloutControls
from scripts.pbs_match_controls import action_correction


def test_conditional_pairs_match_action_posterior_and_blockers():
    torch.set_num_threads(1)
    w=torch.tensor([[[.12,0,.08],[.1,.3,0],[0,.1,.3]]],dtype=torch.float64)
    actual=torch.tensor([[[.1,.8,.4],[.9,.2,.6]]],dtype=torch.float64)
    for actor in (0,1):
        marginal=w.sum(2 if actor==0 else 1);p=(actual*marginal[:,None]).sum(2)
        u=torch.rand((2,100000,2),generator=torch.Generator().manual_seed(17+actor),dtype=torch.float64)
        x,y=sample_action_pairs(w,actual,p,torch.tensor([0,0]),torch.tensor([0,1]),actor,u)
        for a in (0,1):
            observed=torch.bincount(x[a]*3+y[a],minlength=9).double().reshape(3,3)/100000
            likelihood=actual[0,a,:,None] if actor==0 else actual[0,a,None,:]
            expected=w[0]*likelihood/p[0,a]
            assert torch.all(observed[w[0]==0]==0)
            torch.testing.assert_close(observed,expected,atol=.004,rtol=0)


class AlwaysCall(torch.nn.Module):
    def forward(self,x):
        result=x.new_full((len(x),x.shape[1]),-torch.inf);result[:,0]=0;return result


def fixture():
    w=torch.tensor([[[.2,0],[.3,.5]]],dtype=torch.float64)
    truth=torch.tensor([[[1,0,0,1],[0,1,0,0]],[[1,0,0,1],[0,1,1,0]]],dtype=torch.float32)
    class Opp:
        features=torch.tensor([[0.],[1.]])
        models=[AlwaysCall(),AlwaysCall()]
    return w,truth,Opp()


def test_rollout_truth_and_seats_and_correction_zero_mean():
    w,truth,op=fixture();actual=torch.tensor([[[.2,.6],[.3,.1],[.5,.3]]],dtype=torch.float32)
    for actor in (0,1):
        histories=[1] if actor==1 else [3]
        last=torch.tensor([0 if actor==1 else 1])
        cols=torch.tensor([[0,2,4]] if actor==1 else [[0,3,4]]);legal=torch.ones_like(cols,dtype=torch.bool)
        p=(actual.double()*w.sum(2 if actor==0 else 1)[:,None]).sum(2)
        for seat in (0,1):
            sampler=HybridRolloutControls(op,truth,counts=(4,16,10000),seed=12)
            baseline=sampler.baselines(histories,w,actual,p,cols,legal,last,actor,torch.tensor([seat]))
            for a in (1,2):
                weights=w[0]*(actual[0,a,:,None] if actor==0 else actual[0,a,None,:])
                holds=truth[:,:,cols[0,a]-1]
                # The next caller is 1-actor, so the raiser wins iff claim holds.
                wins=holds if seat==actor else 1-holds
                expected=float((weights*wins).sum()/weights.sum())
                assert abs(float(baseline[0,a,-1])-expected)<.025
            all_corrections=torch.stack([action_correction(p,baseline,torch.tensor([a]))[0] for a in range(3)])
            torch.testing.assert_close((p[0,:,None]*all_corrections).sum(0),torch.zeros(3,dtype=torch.float64),atol=1e-14,rtol=0)


def test_nested_counts_and_seed_repeatability():
    w,t,op=fixture();actual=torch.tensor([[[.2,.6],[.3,.1],[.5,.3]]]);p=(actual*w.sum(2)[:,None]).sum(2)
    args=([3],w,actual,p,torch.tensor([[0,3,4]]),torch.ones((1,3),dtype=torch.bool),torch.tensor([1]),0,torch.tensor([0]))
    a=HybridRolloutControls(op,t,counts=(4,16),seed=814)
    b=HybridRolloutControls(op,t,counts=(4,16),seed=814)
    before=torch.get_rng_state().clone();x=a.baselines(*args);y=b.baselines(*args)
    torch.testing.assert_close(x,y,atol=0,rtol=0)
    assert torch.equal(before,torch.get_rng_state())


def test_extra_controls_do_not_change_actual_play():
    from scripts.pbs69_claim_order_eval import evaluate_claim_order
    from scripts.pbs30_runtime import new_model
    from scripts.pbs18_core import game18
    from test_pbs30_range_eval import ToySearch
    torch.set_num_threads(1);torch.manual_seed(73)
    d,t,c=game18();t=t[:,:,:3];search=ToySearch(d,t,new_model(d,t,c,width=16),graph=False)
    class Fixed:
        tag='uniform'
        def probabilities(self,histories,actor):
            rows=[]
            for hid in histories:
                p=np.zeros((len(d),4),np.float32);cols=([0] if hid else [])+list(range(hid.bit_length()+1,4))
                p[:,cols]=1/len(cols);rows.append(p)
            return rows
    class Extra:
        names=['arbitrary']
        def baselines(self,histories,joint,actual,p,cols,legal,last,actor,seat):return cols.double()[:,:,None]*.17
        def stats(self):return {}
    kwargs=dict(search=search,opponent=Fixed(),games=64,log=lambda **kw:None,updates=2,seed=311)
    old=evaluate_claim_order(**kwargs);new=evaluate_claim_order(**kwargs,extra_controls=Extra())
    np.testing.assert_allclose(old['scores'],new['scores'],atol=0,rtol=0)
    for s in (0,1):np.testing.assert_allclose(old['controls'][s],np.array(new['controls'][s])[:,:2],atol=0,rtol=0)
