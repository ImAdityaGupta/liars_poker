import torch
from tests.test_pbs_sog import toy
from scripts.pbs_gsg_search import GSGTree
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
from scripts.pbs_sog_mixed_roots import MixedRootChoiceEngine
from scripts.pbs_sog_matrix_recipe import (
    BudgetChoiceSearch, RelativeMixedChoiceEngine, damp_payoffs, mix_saved_payoffs,
)
from scripts.pbs_sog_fast_choice import FastExplicitChoiceSearch


@torch.no_grad()
def test_disabled_budget_is_identical_and_restores_budget():
    d,t,x,y=toy();net=ChoiceMatrixValue(d,t);net.prepare()
    a=FastExplicitChoiceSearch(d,t,net,updates=32,graph=False).solve(0,x,y)
    search=BudgetChoiceSearch(d,t,net,updates=32,graph=False)
    b=search.solve(0,x,y)
    for p,q in zip(a.p,b.p):torch.testing.assert_close(p,q,rtol=0,atol=0)
    search.early_extra_edges=32
    b=search.solve(0,x,y)
    assert b.metrics['extra_edge_budget']==32 and search.extra_edges==4096


@torch.no_grad()
def test_damping_mixes_actual_payoffs_and_preserves_full_step():
    d,t,_,_=toy();net=ChoiceMatrixValue(d,t)
    previous=torch.full_like(net.correction,4.)
    net.correction.fill_(-3.)
    raw=net.correction.clone();damp_payoffs(net,previous,1.)
    torch.testing.assert_close(net.correction,raw,rtol=0,atol=0)
    damp_payoffs(net,previous,.5)
    torch.testing.assert_close(net.call_payoff,torch.zeros_like(net.call_payoff),rtol=0,atol=0)
    mix_saved_payoffs(net,[previous,raw],[.25,.75])
    torch.testing.assert_close(net.call_payoff,-.5*d.expand_as(net.call_payoff))


@torch.no_grad()
def test_mixed_relative_completion_keeps_supported_values_and_zero_sum():
    torch.set_num_threads(1)
    d,t,x,y=toy();x[0,1]=0
    net=ChoiceMatrixValue(d,t);net.correction.fill_(1.);net.prepare()
    tree=GSGTree(3,0,0,'cpu',2);result=[]
    for cls in (MixedRootChoiceEngine,RelativeMixedChoiceEngine):
        e=cls(tree,d,t,net=net,actual_lasts=[0],graph=False)
        e.compile(x,y);e.advance(128);result.append(e.inspect());e.close()
    for a,b in zip(result[0][0],result[1][0]):torch.testing.assert_close(a,b)
    torch.testing.assert_close(result[0][2][1],result[1][2][1])
    torch.testing.assert_close(result[0][2][0][:,0]*x,result[1][2][0][:,0]*x)
    for _,_,v,_ in result:
        torch.testing.assert_close((v[0][:,0]*x).sum()+(v[1][:,0]*y).sum(),d.new_zeros(()),atol=1e-12,rtol=0)


@torch.no_grad()
def test_matrix_fit_data_skips_unused_features_without_changing_targets_or_weights():
    from scripts.pbs_sog_learning_lab import FitData
    from scripts.pbs18_value_v2 import FeatureValueNet
    d,t,x,y=toy()
    net=FeatureValueNet(d,t,torch.eye(len(d),dtype=d.dtype),width=8)
    rows=[dict(x=x[0],y=y[0],last=i%3,actor=i%2,history=i+1,
               v0=d.new_zeros(len(d)),v1=d.new_zeros(len(d))) for i in range(20)]
    old=FitData(net,rows);fast=FitData(net,rows,build_features=False)
    for name in ('x','y','last','actor','target','train','valid','posterior','weights'):
        torch.testing.assert_close(getattr(old,name),getattr(fast,name),rtol=0,atol=0)
    assert not hasattr(fast,'f') and not hasattr(fast,'baseline')


@torch.no_grad()
def test_inplace_choice_policy_preserves_solve_and_growth_state_releases_engine():
    import gc,weakref
    from scripts.pbs_sog_fast_choice import FastExplicitChoiceEngine
    from scripts.pbs_sog import retain_growth_state,transfer_growth
    class Previous(FastExplicitChoiceEngine):
        def update_choice_policy(self):
            mass=self.choice_reg.sum(1,keepdim=True)
            self.choice_p.copy_(torch.where(mass>0,self.choice_reg/mass.clamp_min(1e-30),.5))
    d,t,x,y=toy();net=ChoiceMatrixValue(d,t);net.correction.normal_(std=.8);net.prepare()
    for actor in (0,1):
        tree=GSGTree(3,-1,actor,'cpu',2);results=[]
        for cls in (Previous,FastExplicitChoiceEngine):
            e=cls(tree,d,t,net=net,graph=False,protected=actor)
            e.compile(x,y,x.new_full(x.shape,.1));e.advance(64)
            results.append([z.clone() for z in (*e.p,*e.reg,e.choice_p,e.choice_sum,*e.inspect()[2])]);e.close()
        for a,b in zip(*results):torch.testing.assert_close(a,b,rtol=0,atol=0)
        saved=retain_growth_state(e);ref=weakref.ref(e);del e;gc.collect();assert ref() is None
        wider=GSGTree(3,-1,actor,'cpu',2,[3])
        target=FastExplicitChoiceEngine(wider,d,t,net=net,graph=False,protected=actor)
        target.compile(x,y,x.new_full(x.shape,.1));transfer_growth(saved,target)
        torch.testing.assert_close(target.gadget_reg,saved.gadget_reg,rtol=0,atol=0)
        assert all(float(z.abs().max())==0 for z in target.sums)
        target.close()
