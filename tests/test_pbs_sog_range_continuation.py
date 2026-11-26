import torch
from tests.test_pbs_sog import toy
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
from scripts.pbs_sog_fast_choice import FastExplicitChoiceEngine
from scripts.pbs_sog_range_continuation import IndependentChoiceEngine,RangeContinuationService,RangeContinuationSearch
from scripts.pbs_gsg_search import GSGTree
from scripts.pbs_last_claim_game import LastClaimGame
from scripts.pbs_last_claim_batched import BatchedRangeGames,backward_belief_policy


@torch.no_grad()
def test_independent_matrix_engine_matches_grouped_for_identical_matrices():
    d,t,x,y=toy();net=ChoiceMatrixValue(d,t);net.correction.uniform_(-.4,.4)
    for actor,last in ((0,-1),(1,0)):
        tree=GSGTree(3,last,actor,'cpu',2)
        a=FastExplicitChoiceEngine(tree,d,t,net=net,graph=False)
        b=IndependentChoiceEngine(tree,d,t,net=net,graph=False)
        a.configure(x,y);b.configure(x,y);a.advance(32);b.advance(32)
        aa=a.inspect();bb=b.inspect()
        for group_a,group_b in zip(aa,bb):
            for va,vb in zip(group_a,group_b):torch.testing.assert_close(va,vb,rtol=1e-8,atol=1e-10)


@torch.no_grad()
def test_service_preserves_individual_beliefs_actor_sign_and_query_order():
    d,t,x,y=toy();ref=LastClaimGame(d,t).uniform()
    service=RangeContinuationService(d,t,ref,batch=2,graph=False)
    xx=torch.cat((x,y,x.flip(-1)));yy=torch.cat((y,x,y.flip(-1)));states=torch.tensor([1,2,1])
    for actor in (0,1):
        out=d.new_empty(3,len(d),len(d));service.fill(out,states,actor,xx,yy)
        for i in range(3):
            g=BatchedRangeGames(d,t,1,start_state=1,initial_policy=ref)
            g.configure(states[i:i+1],torch.tensor([actor]),xx[i:i+1],yy[i:i+1])
            p,v=backward_belief_policy(g,g.uniform());expected=v[0,actor,int(states[i])]*d
            if actor:expected=-expected.T
            torch.testing.assert_close(out[i],expected,rtol=1e-10,atol=1e-10)
        perm=torch.tensor([2,0,1]);other=torch.empty_like(out)
        service.fill(other,states[perm],actor,xx[perm],yy[perm])
        torch.testing.assert_close(other,out[perm],rtol=1e-10,atol=1e-10)


@torch.no_grad()
def test_search_repeats_without_hidden_state_and_keeps_fixed_leaf_game():
    d,t,x,y=toy();net=ChoiceMatrixValue(d,t);ref=LastClaimGame(d,t).uniform()
    service=RangeContinuationService(d,t,ref,batch=2,graph=False)
    search=RangeContinuationSearch(d,t,net,service=service,updates=40,pilot_updates=4,
                                   extra_edges=0,passes=0,terminal_cutoff=0,graph=False)
    a=search.solve(0,x,y);b=search.solve(0,x,y)
    for seat in (0,1):torch.testing.assert_close(a.p[seat],b.p[seat],rtol=0,atol=0)
    assert a.metrics['updates']==40
    leaf=a.e.continuation;ids=a.e.tree.boundary
    assert (leaf.abs()<=d[None]+1e-12).all()
    assert a.metrics['range_continuation']['frontiers']==len(ids)
