import numpy as np
import torch
from scripts.pbs_match_controls import action_correction,fit_coefficients,summarize_controlled
from scripts.pbs30_range_eval import evaluate_ranges
from scripts.pbs30_runtime import new_model
from scripts.pbs18_core import game18
from test_pbs30_range_eval import ToySearch,exact_hand_matrix


def test_action_control_has_zero_expectation_even_with_bad_baseline():
    p=torch.tensor([[.1,.2,.7]],dtype=torch.float64)
    b=torch.tensor([[[9.,-2.],[-4.,3.],[.2,.4]]],dtype=torch.float64)
    corrections=torch.stack([action_correction(p,b,torch.tensor([a]))[0] for a in range(3)])
    torch.testing.assert_close((p[0,:,None]*corrections).sum(0),torch.zeros(2,dtype=torch.float64),atol=1e-14,rtol=0)


def test_controls_preserve_play_and_batch_independent_streams():
    torch.set_num_threads(1);torch.manual_seed(195)
    d,t,c=game18();t=t[:,:,:3]
    search=ToySearch(d,t,new_model(d,t,c,width=16),graph=False)
    args=dict(search=search,updates=2,particles=1,trajectories=512,seconds=120,
              log=lambda **kw:None,opponent='uniform',stream_seed=718,return_scores=True)
    a=evaluate_ranges(**args,batch=64)
    b=evaluate_ranges(**args,batch=256,controls=True,control_coefficients=[[.7,.2],[.7,.2]])
    np.testing.assert_allclose(a['scores'],b['scores'],atol=1e-7,rtol=0)
    for seat in (0,1):
        expected=exact_hand_matrix(search,seat,'uniform')
        s=b['seats'][seat]
        assert abs(s['win_percent']/100-expected)<5*s['standard_error']+.0001
        assert len(b['controls'][seat])==512


def test_independent_coefficient_fit_reduces_variance_without_clipping():
    rng=np.random.default_rng(42)
    z=rng.normal(size=(4000,2));y=.4+.1*z[:,0]+.2*z[:,1]+rng.normal(scale=.01,size=4000)
    coeff=fit_coefficients(y[:2000],z[:2000])
    result=summarize_controlled(y[2000:],z[2000:],coeff)
    assert result['variance']<result['raw_variance']/100
    assert abs(result['win_percent']-40)<.1


def test_both_seat_pool_matches_individual_seats_and_controls():
    from scripts.pbs69_pool_eval import evaluate_pool
    torch.set_num_threads(1);torch.manual_seed(41)
    d,t,c=game18();t=t[:,:,:3]
    search=ToySearch(d,t,new_model(d,t,c,width=16),graph=False)
    class Fixed:
        tag='uniform'
        def probabilities(self,histories,actor):
            rows=[]
            for hid in histories:
                p=np.zeros((len(d),4),np.float32)
                cols=([0] if hid else [])+list(range(hid.bit_length()+1,4))
                p[:,cols]=1/len(cols);rows.append(p)
            return rows
    old=evaluate_ranges(search,2,1,128,120,lambda **kw:None,opponent='uniform',
        batch=64,stream_seed=310,controls=True,return_scores=True)
    new=evaluate_pool(search,Fixed(),128,lambda **kw:None,updates=2,seed=310,controls=True)
    np.testing.assert_allclose(old['scores'],new['scores'],atol=2e-7,rtol=0)
    np.testing.assert_allclose(old['controls'],new['controls'],atol=2e-7,rtol=0)
    multi=evaluate_pool(search,[Fixed(),Fixed()],16,lambda **kw:None,updates=2,seed=310,controls=True)
    for i in range(2):
        single=evaluate_pool(search,Fixed(),16,lambda **kw:None,updates=2,seed=310+i*1000000007,controls=True)
        np.testing.assert_allclose(multi['comparisons'][i]['scores'],single['scores'],atol=2e-7,rtol=0)
        np.testing.assert_allclose(multi['comparisons'][i]['controls'],single['controls'],atol=2e-7,rtol=0)


def test_claim_order_matches_turn_order_through_deeper_histories():
    from scripts.pbs69_pool_eval import evaluate_pool
    from scripts.pbs69_claim_order_eval import evaluate_claim_order
    torch.set_num_threads(1);torch.manual_seed(74)
    d,t,c=game18();t=t[:,:,:6]
    search=ToySearch(d,t,new_model(d,t,c,width=16),graph=False)
    class Fixed:
        tag='uniform'
        def probabilities(self,histories,actor):
            rows=[]
            for hid in histories:
                p=np.zeros((len(d),7),np.float32)
                cols=([0] if hid else [])+list(range(hid.bit_length()+1,7))
                p[:,cols]=1/len(cols);rows.append(p)
            return rows
    args=dict(search=search,opponent=[Fixed(),Fixed()],games=128,log=lambda **kw:None,updates=2,seed=418,controls=True)
    old=evaluate_pool(**args);new=evaluate_claim_order(**args)
    for i in range(2):
        np.testing.assert_allclose(old['comparisons'][i]['scores'],new['comparisons'][i]['scores'],atol=2e-7,rtol=0)
        np.testing.assert_allclose(old['comparisons'][i]['controls'],new['comparisons'][i]['controls'],atol=2e-7,rtol=0)


def test_precision_pools_merge_observations_and_use_distinct_streams(monkeypatch,tmp_path):
    from scripts import pbs69_precision_eval as module
    seeds=[]
    def fake(search,opponent,games,log,**kw):
        seeds.append(kw['seed']);v=.2 if len(seeds)==1 else .8
        return dict(scores=[[v]*games,[1-v]*games],controls=[[[0.,0.]]*games]*2)
    monkeypatch.setattr(module,'evaluate_claim_order',fake)
    class Search:
        def clear(self):pass
    class Opponent:tag='B'
    result=module.evaluate_precision(Search(),[Opponent()],6,[[[1.,0.],[1.,0.]]],
        lambda **kw:None,123,tmp_path,max_pool=4)
    assert seeds==[123,10000142]
    assert result['comparisons'][0]['seats'][0]['games']==6
    assert abs(result['comparisons'][0]['seats'][0]['win_percent']-40)<1e-10
    assert len(list(tmp_path.glob('pool_*.json')))==2
