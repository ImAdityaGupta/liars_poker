import torch
from scripts.pbs_half_call_baseline import HalfCallValue
from scripts.pbs_baseline_learning import HalfBroadSearch
from scripts.pbs_protected_supervision import ProtectedCapture,META
from scripts.pbs_simple_leaf_search import SimplePersistentLeaf
from scripts.pbs_broad_collection import collect
from tests.test_pbs_simple_leaves import tiny,valid_range


def test_half_persistent_leaf_matches_model_both_roles_and_sparse_beliefs():
    d,t,c=tiny();net=HalfCallValue(d,t,c,width=16).eval()
    x=valid_range(torch.rand(3,3));y=valid_range(torch.rand(3,3));x[0]=torch.tensor([1.,0,0])
    last=torch.tensor([0,1,2])
    for actor in (0,1):
        leaf=SimplePersistentLeaf(net,last,actor,chunk=2)
        got=leaf(x,y);expected=net(last,x,y,actor)
        for seat,mass in enumerate((y@d.T,x@d)):
            torch.testing.assert_close(got[seat],expected[seat]*mass,atol=2e-6,rtol=2e-6)


def test_specialized_capture_has_exact_public_provenance_and_no_rng_effect():
    d,t,c=tiny();net=HalfCallValue(d,t,c,width=16).eval();x=valid_range(torch.rand(2,3));y=x.roll(1,1)
    cap=ProtectedCapture(d.device,151560,captures=2);cap.set_context([1,1],12)
    search=HalfBroadSearch(d,t,net,terminal_cutoff=0,capture=cap,batches=(2,2,2),opening_updates=12)
    # Force specialized two-action path in this small unit-test game.
    search.depth=lambda last:2
    torch.manual_seed(151561);before=torch.get_rng_state().clone()
    got=search.solve(0,1,x,y,12)
    assert torch.equal(torch.get_rng_state(),before)
    q=cap.finish();assert q is not None and all(k in q for k in META)
    assert bool((q['query_ply']==3).all()) and bool((q['source_ply']==1).all())
    for lo,hi,last in zip(q['history_lo'],q['history_hi'],q['last']):
        history=int(lo)|(int(hi)<<62)
        assert history.bit_count()==3 and history.bit_length()-1==int(last)
    cap.enabled=False;expected=search.solve(0,1,x,y,12)
    for key in ('sampled_policy','belief_policy'):torch.testing.assert_close(got[key],expected[key],atol=0,rtol=0)


def test_complete_small_game_collection_and_frontier_capture():
    d,t,c=tiny();net=HalfCallValue(d,t,c,width=16).eval()
    cap=ProtectedCapture(d.device,151562,captures=2)
    search=HalfBroadSearch(d,t,net,capture=cap,opening_updates=8,batches=(2,2,2))
    data,stats=collect(search,16,8,lambda **kw:None,opening_updates=8)
    assert stats['episodes']==16 and bool(torch.isfinite(data['v0']).all())
    q=cap.finish();assert q is not None
    assert bool((q['query_ply'][q['stratum']==0]==4).all())
