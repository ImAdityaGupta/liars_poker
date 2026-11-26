import torch
import pytest
from tests.test_pbs_sog import toy
from scripts.pbs_gsg_search import GSGTree
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
from scripts.pbs_sog_explicit_choice import ExplicitChoiceEngine
from scripts.pbs_sog_call_search import DirectCallEngine


@torch.no_grad()
def test_explicit_choice_leaf_scalar_and_reach_average():
    d,t,x,y=toy();net=ChoiceMatrixValue(d,t);net.correction.normal_(std=.7);net.prepare()
    for actor in (0,1):
        tr=GSGTree(3,-1,actor,'cpu',2);e=ExplicitChoiceEngine(tr,d,t,net=net,graph=False)
        e.configure(x,y);e.advance(30);p,reach,v,br=e.inspect()
        cp=e.choice_average()
        for flat,node in enumerate(tr.boundary.tolist()):
            last=int(tr.lasts[node]);own=reach[actor][0,node];opp=reach[1-actor][0,node]
            exact=net.call_utility[last]*d;learned=net.call_payoff[last]
            payoff=cp[flat,0,:,None]*exact+cp[flat,1,:,None]*learned
            expected_a=payoff@opp;expected_o=-(own@payoff)
            got_a=e.leaves(reach,actor)[0,flat];got_o=e.leaves(reach,1-actor)[0,flat]
            torch.testing.assert_close(got_a,expected_a);torch.testing.assert_close(got_o,expected_o)
        for seat in (0,1):assert (br[seat][:,0]>=v[seat][:,0]-1e-12).all()
        torch.testing.assert_close((v[0][:,0]*x).sum(),-(v[1][:,0]*y).sum())
        before=e.choice_sum.clone();e.inspect();torch.testing.assert_close(before,e.choice_sum)


@torch.no_grad()
def test_explicit_choice_converges_on_batched_small_games():
    d,t,x,y=toy();net=ChoiceMatrixValue(d,t);net.correction.normal_(std=1.);net.prepare()
    tr=GSGTree(3,-1,0,'cpu',2);e=ExplicitChoiceEngine(tr,d,t,net=net,graph=False)
    e.configure(x,y);e.advance(512);_,_,_,br=e.inspect()
    gap=((br[0][:,0]*x).sum()+(br[1][:,0]*y).sum())/(x*(y@d.T)).sum()
    assert gap<.003,float(gap)


@torch.no_grad()
def test_explicit_choice_gpu_graph_matches_eager():
    if not torch.cuda.is_available():pytest.skip('GPU unavailable')
    d,t,x,y=toy('cuda');net=ChoiceMatrixValue(d,t);net.correction.normal_(std=.7);net.prepare()
    tr=GSGTree(3,-1,0,'cuda',2);results=[]
    for graph in (False,True):
        e=ExplicitChoiceEngine(tr,d,t,net=net,graph=graph)
        e.compile(x,y);e.advance(96)
        results.append([z.clone() for z in (*e.p,*e.sums,e.choice_p,e.choice_sum,*e.inspect()[2])])
        e.close()
    for a,b in zip(*results):torch.testing.assert_close(a,b,rtol=1e-10,atol=1e-12)


@torch.no_grad()
def test_duplicate_call_option_matches_call_game_with_and_without_gadget():
    """A second identical terminal action must not alter the searched policy."""
    d,t,x,y=toy();net=ChoiceMatrixValue(d,t);net.prepare()
    for actor in (0,1):
        for protected in (None,actor):
            tr=GSGTree(3,-1,actor,'cpu',2);results=[]
            for cls in (DirectCallEngine,ExplicitChoiceEngine):
                e=cls(tr,d,t,net=net,graph=False,protected=protected)
                optout=None if protected is None else x.new_full(x.shape,.15)
                e.configure(x,y,optout);e.advance(256)
                p,reach,values,br=e.inspect()
                results.append([z.clone() for z in (*p,*values,*br)])
            for a,b in zip(*results):torch.testing.assert_close(a,b,rtol=1e-9,atol=1e-11)


@torch.no_grad()
def test_query_capture_does_not_change_explicit_game_search():
    from scripts.run_pbs_sog_matrix_cycles import MatrixRecordingSearch
    from scripts.pbs_sog_explicit_choice import ExplicitChoiceSearch
    d,t,x,y=toy();net=ChoiceMatrixValue(d,t);net.correction.normal_(std=.5);net.prepare()
    pool={};recording=MatrixRecordingSearch(d,t,net,pool,0,32)
    recording.graph=False;recording.terminal_cutoff=0;recording.passes=0
    reference=ExplicitChoiceSearch(d,t,net,updates=32,passes=0,terminal_cutoff=0,graph=False)
    a=recording.solve(0,x,y);b=reference.solve(0,x,y)
    for u,v in zip((*a.p,*a.values,*a.br),(*b.p,*b.values,*b.br)):
        torch.testing.assert_close(u,v,rtol=0,atol=0)
    assert pool and all(r['last']>=0 for r in pool.values())
