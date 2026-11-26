import torch
from scripts.pbs_call_depth import CallTree,LayerCallDepthEngine
from scripts.pbs_adaptive_call import AdaptiveCallSearch,adaptive_depth,edge_count
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs_terminal_solver import TerminalEngine
from tests.test_pbs_simple_leaves import tiny,valid_range
from tests.test_pbs_call_depth import expanded_policy


def test_complete_tail_matches_full_tree_values_and_cfr():
    d,t,c=tiny();x=valid_range(torch.rand(2,3));y=valid_range(torch.rand(2,3))
    for actor in (0,1):
        full=SharedMassTree(d,t,0,actor,depth=None,shared_calls=True)
        short=CallTree(d,t,0,actor,adaptive_depth(t.shape[-1]-1))
        p=short.normalize_strategy(torch.rand(2,short.e,3))
        expected=full.evaluate(expanded_policy(short,full,p),x,y)
        actual=short.evaluate(p,x,y)
        for s in (0,1):torch.testing.assert_close(actual['values'][s],expected['values'][s])
        a=LayerCallDepthEngine(short,2,False).run(x,y,32,values=True)
        b=TerminalEngine(full,2,False).run(x,y,32)
        for s in (0,1):torch.testing.assert_close(a['values'][s],b['values'][s],atol=3e-5,rtol=3e-5)


def test_selected_extension_retains_actions_and_frontier_parity():
    d,t,c=tiny();base=CallTree(d,t,-1,0,2)
    extended=CallTree(d,t,-1,0,2,extensions=(3,5))
    assert extended.depth==4
    for i,m in enumerate(base.masks):
        dest=extended.masks.index(m)
        assert int(base.degrees[i])==int(extended.degrees[dest])
    ends=((extended.child<0)&(extended.column>0)).nonzero().flatten()
    assert all((extended.masks[int(extended.parent[e])].bit_count()+1)%2==0 for e in ends)
    assert edge_count(t.shape[-1],2,True)==base.e


def test_adaptive_scoring_completes_with_odd_terminal_tails():
    from scripts.pbs69_claim_order_eval import evaluate_claim_order
    d,t,c=tiny();h,k=len(d),t.shape[-1]
    class Uniform:
        def tensor_probabilities(self,histories,actor):
            p=d.new_ones((len(histories),h,k+1))
            for i,v in enumerate(histories):
                p[i,:,1:int(v).bit_length()+1]=0
                if not v:p[i,:,0]=0
            return p/p.sum(-1,keepdim=True)
    result=evaluate_claim_order(AdaptiveCallSearch(d,t,graph=False),Uniform(),24,lambda **kw:None,
                               updates=16,controls=False,seed=151569)
    assert all(0<=v<=1 for s in result['scores'] for v in s)
