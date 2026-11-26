import numpy as np
import pytest
import torch
from scripts.pbs18_persistent import ExactCompletion, engine, grow
from scripts.pbs18_selection import exact_frontiers, selection_scores, choose
from scripts.pbs_gsg_search import GSGTree
from tests.test_pbs18_persistent import fixture


@torch.no_grad()
@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_exact_selection_responses_are_best_responses_and_read_only(device):
    if device == 'cuda' and not torch.cuda.is_available(): pytest.skip('CUDA unavailable')
    d,t,net,_ = fixture(device, torch.float64)
    e = engine(d,t,net,[3,15]); e.advance(31); exact=ExactCompletion(d,t)
    state = [*e.reg,*e.sums,*e.p,e.choice_reg,e.choice_sum,e.counter]
    saved = [x.clone() for x in state]
    out = exact_frontiers(e,exact,verify=True)
    gap = exact.score(e)['gap_percent']
    assert abs(50*sum(out['root_gain'])-gap) < 1e-8
    ordinary,_ = selection_scores(e,'reach',exact)
    np.testing.assert_allclose(ordinary[0],out['reach'][0],rtol=1e-12,atol=1e-14)
    for x,y in zip(state,saved): torch.testing.assert_close(x,y,rtol=0,atol=0)
    for rule in ('reach','restricted','exact_reach','damage','damage_mix','continue','continue_response','explore'):
        scores,shares=selection_scores(e,rule,exact)
        selected,cost,_=choose(e.tree,scores,shares,30)
        tr=GSGTree(t.shape[-1],-1,0,d.device,2,list(e.tree.extensions)+selected)
        assert tr.e-e.tree.e==cost and cost<=30
    e.close()


@torch.no_grad()
def test_continuation_exposure_excludes_frontier_calls():
    d,t,net,_=fixture();e=engine(d,t,net);e.advance(13);exact=ExactCompletion(d,t)
    entry,_=selection_scores(e,'reach',exact)
    exposure,_=selection_scores(e,'continue',exact)
    assert (exposure<=entry+1e-14).all()
    e.choice_sum[:,0]=1;e.choice_sum[:,1]=0
    exposure,_=selection_scores(e,'continue',exact)
    assert (exposure==0).all()
    e.close()


@torch.no_grad()
def test_selection_uses_budget_and_preserves_frontier_regrets():
    d,t,net,_=fixture();e=engine(d,t,net);e.advance(16)
    exact=ExactCompletion(d,t)
    scores,shares=selection_scores(e,'restricted',exact)
    selected,cost,_=choose(e.tree,scores,shares,50)
    n=grow(e,GSGTree(t.shape[-1],-1,0,d.device,2,selected),'reset_average')
    assert n.tree.e-e.tree.e==cost
    assert int(n.counter)==0 and all(float(z.abs().sum())==0 for z in n.sums)
    assert float(n.reg[0].sum()+n.reg[1].sum())>0
    n.close()
