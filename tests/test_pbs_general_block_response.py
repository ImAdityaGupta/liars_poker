import numpy as np
import pytest
import torch
from scripts.pbs_general_block_response import GeneralPopulation,observe_uniform,observe_gsg,Topology
from scripts.pbs_block_response_service import BlockPopulation,BlockD1,OpeningBank
from scripts.pbs_matrix_extension import ScheduledAgent
from tests.test_pbs_block_response_service import small_search
from scripts.pbs_gsg_search import GSGSearch


def test_even_blocks_match_existing_exact_moment_service():
    s=small_search();a=ScheduledAgent(s,5);x=torch.full((1,3),1/3);draws=torch.tensor([1,3,5])
    pkt=observe_uniform(a,-1,0,x,x,draws)
    bank=OpeningBank(pkt.mean[0],pkt.sampled,pkt.belief,draws,5)
    for seat,history in ((1,0),(0,7)):
        old=BlockPopulation(s,seat,5,3,opening_bank=bank,seed=191904,batch=3)
        new=GeneralPopulation(a,seat,pkt,draws,particles=3,batch=3)
        # Use the same deterministic independent stratified past draws.
        new.draw=lambda root,p:int(old.draw_bank(root)[p])
        oa,na=BlockD1(old),BlockD1(new)
        oa.choices([history]);na.choices([history])
        np.testing.assert_allclose(na.q[history],oa.q[history],atol=2e-6)


def test_odd_block_transition_uses_actual_actor_and_matching_average():
    s=small_search(middle=3);a=ScheduledAgent(s,5)
    x=torch.full((1,3),1/3);draws=torch.tensor([1,3,5]);pkt=observe_uniform(a,-1,0,x,x,draws)
    pop=GeneralPopulation(a,1,pkt,draws,particles=3,batch=3)
    history=sum(1<<i for i in range(7))
    pop.query([history])
    assert (history,0) in pop.states
    assert pop.plan(history,0)[0].actor==1
    assert np.isfinite(pop.probs[history]).all()
    np.testing.assert_allclose(pop.probs[history].sum(1),1,atol=1e-6)


def test_observer_is_actual_sampled_policy_both_actors():
    s=small_search(middle=3);a=ScheduledAgent(s,5)
    x=torch.tensor([[.2,.3,.5]]);y=torch.tensor([[.6,.3,.1]])
    for actor in (0,1):
        packet=observe_uniform(a,2,actor,x,y,torch.tensor([3]))
        result=s.solve(2,actor,x,y,5,torch.tensor([3]),values=False)
        torch.testing.assert_close(packet.sampled,result['sampled_policy'],atol=0,rtol=0)
        torch.testing.assert_close(packet.belief,result['belief_policy'],atol=0,rtol=0)


def test_irregular_topology_stops_at_actual_boundary():
    from scripts.pbs_gsg_search import GSGTree
    tr=GSGTree(9,-1,0,'cpu',4,[15]);topo=Topology(tr)
    node,path,boundary=topo.route(0,31)
    assert boundary is None and len(path)==5
    node,path,boundary=topo.route(0,79)
    assert boundary is None
    node,path,boundary=topo.route(0,119)
    assert boundary==23 and len(path)==4


def test_gsg_moments_match_explicit_policy_products_with_omitted_hands():
    s=small_search();d,t=s.d,s.t[:,:,:6]
    g=GSGSearch(d,t,passes=0,terminal_cutoff=1,mass_budget=.2,graph=False)
    x=torch.tensor([[.99,.005,.005]]);y=torch.tensor([[.98,.01,.01]])
    root=1;T=5
    engine,cx,cy,mapping,metrics=g.prepare(0,1,x,y)
    from scripts.pbs_recursive_growth import FullHandRows
    from scripts.pbs_general_block_response import gsg_mean_rows
    tr=engine.tree;topo=Topology(tr);expected=torch.zeros(1,tr.e,3)
    def observe(it,_,p,b):
        pp=FullHandRows(tr,p,mapping,d,t,x,y).rows(range(tr.e))
        for node,mask in enumerate(topo.masks):
            hid=root|(mask<<1);_,path,_=topo.route(root,hid)
            for e in topo.outgoing(node):
                own=torch.ones(1,3)
                for actor,pe in path:
                    if actor==topo.actors[node]:own*=pp[:,pe]
                expected[:,e].add_(it*own*pp[:,e]/(T*(T+1)/2))
    engine.stream(cx,cy,T,{i:None for i in range(1,T+1)},observe)
    got=gsg_mean_rows(engine,mapping,d,t,x,y,range(tr.e),T)
    torch.testing.assert_close(got,expected,atol=2e-7,rtol=2e-6)


def test_independent_scorer_plays_odd_blocks_and_resumes_identically():
    from scripts.pbs_general_d1_eval import TensorRows,initial,play,finish
    s=small_search(middle=3);a=ScheduledAgent(s,5);x=torch.full((1,3),1/3);draws=torch.tensor([1,3,5])
    pkt=observe_uniform(a,-1,0,x,x,draws)
    for seat in (0,1):
        pop=GeneralPopulation(a,seat,pkt,draws,particles=3,batch=3);att=BlockD1(pop)
        result=s.solve(-1,0,x,x,5,torch.tensor([4]),values=False)
        rows=TensorRows(s.tree(-1,0),result['sampled_policy'],result['belief_policy'])
        st=initial(s.d,seat,191911+seat)
        prefix=play(a,att,st,rows,0,stop_ply=3)
        resumed=finish(a,att,prefix)
        whole=play(a,att,st,rows,0)
        whole=finish(a,att,whole)
        assert resumed['actions']==whole['actions']
        assert resumed['score']==whole['score']
        assert resumed['controls']==whole['controls']
        assert 0<=whole['score']<=1


def test_duplicate_public_beliefs_keep_independent_requested_draws():
    s=small_search(middle=3);a=ScheduledAgent(s,5)
    x=torch.tensor([[.2,.3,.5],[.6,.3,.1]]);y=x.flip(0)
    inverse=torch.tensor([0,1,0,1]);draws=torch.tensor([1,2,4,5])
    packed=observe_uniform(a,2,1,x,y,draws,inverse=inverse)
    for i in range(4):
        alone=observe_uniform(a,2,1,x[inverse[i]:inverse[i]+1],y[inverse[i]:inverse[i]+1],draws[i:i+1])
        torch.testing.assert_close(packed.mean[i],alone.mean[0],atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(packed.sampled[i],alone.sampled[0],atol=1e-6,rtol=1e-5)
