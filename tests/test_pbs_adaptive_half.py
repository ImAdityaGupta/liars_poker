import torch
from tests.test_pbs_block_response_service import small_search
from scripts.pbs_adaptive_half import choose_growing_tree,AdaptiveHalfSearch
from scripts.pbs_selective_frontier import SelectiveFrontierTree


def test_growing_tree_is_public_deterministic_and_respects_cost():
    s=small_search();x=torch.tensor([[.2,.3,.5]]);y=torch.tensor([[.4,.1,.5]])
    s.net.zero_residual=True
    a,log=choose_growing_tree(s.d,s.t,s.net,0,0,x,y,fraction=.4,probe_updates=4,passes=2)
    b,_=choose_growing_tree(s.d,s.t,s.net,0,0,x,y,fraction=.4,probe_updates=4,passes=2)
    assert a.masks==b.masks
    shallow=SelectiveFrontierTree(s.d,s.t,0,0)
    full=SelectiveFrontierTree(s.d,s.t,0,0,extensions=[m for m in shallow.masks if m.bit_count()==2])
    assert a.e-shallow.e<=int(.4*(full.e-shallow.e))
    assert a.e-shallow.e==log[-1]['used_edges']
    for level in a.levels:
        for node in level['nodes'].tolist():
            degree=int(a.degrees[node]);last=int(a.lasts[node])
            assert degree in (0,a.k-last)


def test_selected_block_survives_clear_and_keeps_private_iterate_contract():
    s=small_search();s.net.zero_residual=True
    class TinyAdaptive(AdaptiveHalfSearch):
        def depth(self,last):return 4 if last<0 else 2
    search=TinyAdaptive(s.d,s.t,s.net,terminal_cutoff=0,probe_updates=3,passes=2,fraction=.4)
    x=torch.tensor([[.2,.3,.5]]);y=torch.tensor([[.4,.1,.5]])
    result=search.solve(0,0,x,y,7,torch.tensor([3]),values=False,trace=True)
    tree=search.tree(0,0);masks=tree.masks.copy()
    torch.testing.assert_close(result['sampled_policy'],result['trace'][2],atol=0,rtol=0)
    torch.testing.assert_close(result['belief_policy'],result['belief_trace'][2],atol=0,rtol=0)
    search.clear()
    assert search.tree(0,0) is tree and tree.masks==masks
    assert result['sampled_policy'].shape[1]==tree.e
