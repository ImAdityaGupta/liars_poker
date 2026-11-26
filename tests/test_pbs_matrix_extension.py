"""Different agent budgets and scoring-only controls must not change play."""
import numpy as np
import torch
from tests.test_pbs_pairwise_matrix import fixture, StreamingToy
from scripts.pbs_pairwise_search_eval import evaluate_search_pair
from scripts.pbs_matrix_extension import ScheduledAgent
from scripts.pbs69_claim_order_eval import evaluate_claim_order


def test_agent_budget_isolation():
    d,t=fixture();base=StreamingToy(d,t,4,1)
    a=ScheduledAgent(base,3);b=ScheduledAgent(StreamingToy(d,t,4,2),7)
    assert a.budget(-1,4096)==3 and b.budget(20,4096)==7
    result=evaluate_search_pair([a,b],8,lambda **kw:None,seed=781,updates=4096,controls=False)
    assert np.isfinite(result['scores']).all()


def test_external_controls_do_not_change_raw_play():
    d,t=fixture()
    class Provider:
        names=['test']
        def baselines(self,histories,W,actual,p,columns,legal,current,actor,seat):
            return (columns.double()/10)[:,:,None]
        def stats(self):return {}
    agents=[ScheduledAgent(StreamingToy(d,t,4,1),5),ScheduledAgent(StreamingToy(d,t,2,2),3)]
    plain=evaluate_search_pair(agents,20,lambda **kw:None,seed=121,controls=False)
    scored=evaluate_search_pair(agents,20,lambda **kw:None,seed=121,control_provider=Provider())
    np.testing.assert_array_equal(plain['scores'],scored['scores'])
    assert scored['control_names']==['test']


def test_multi_opponent_partial_pool_matches_final():
    d,t=fixture()
    class Opp:
        tag='fixed'
        def tensor_probabilities(self,histories,actor):
            p=d.new_zeros((len(histories),len(d),8))
            for i,h in enumerate(histories):
                last=int(h).bit_length()-1;p[i,:,last+2:]=1
                if last>=0:p[i,:,0]=1
            return p/p.sum(2,keepdim=True)
    chunks=[];agent=StreamingToy(d,t,4,1)
    # Claim-order uses the stream_blocks interface for deeper local blocks.
    agent.stream_blocks=lambda last,actor,x,y,updates,draws,callback: callback(0,len(x),
        *[agent.solve(last,actor,x,y,updates,draws,values=False)[k] for k in ('sampled_policy','belief_policy')])
    out=evaluate_claim_order(agent,[Opp(),Opp()],8,lambda **kw:None,updates=4,seed=113,
        controls=False,cohort_size=4,cohort_callback=chunks.append)
    assert len(chunks)==2 and chunks[-1]['completed_per_seat']==8
    for old,new in zip(chunks[-1]['comparisons'],out['comparisons']):
        np.testing.assert_array_equal(old['scores'],new['scores'])
