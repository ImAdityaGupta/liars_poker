import pytest
import torch
from tests.test_pbs_block_response_service import small_search
from scripts.pbs_call_depth import CallTree,LayerCallDepthEngine
from scripts.pbs_terminal_memory import normalize_layers,terminal_certificate,solve_terminal_reference


@pytest.mark.parametrize('actor',[0,1])
def test_layer_finalization_and_sequential_certificate_match_existing(actor):
    s=small_search();tree=CallTree(s.d,s.t,2,actor,depth=8)
    x=torch.tensor([[.2,.3,.5]]);y=torch.tensor([[.4,.1,.5]])
    engine=LayerCallDepthEngine(tree,1,graph=False)
    engine.run(x,y,24,values=False)
    reference=tree.normalize_strategy(engine.sums)
    got=normalize_layers(engine.sums,engine.layers)
    torch.testing.assert_close(got,reference,atol=0,rtol=0)
    expected=tree.evaluate(reference,x,y);score=terminal_certificate(tree,got,x,y)
    for key in score:torch.testing.assert_close(score[key],expected[key],atol=0,rtol=0)
    policy,score=solve_terminal_reference(tree,x,y,24)
    torch.testing.assert_close(policy,reference,atol=0,rtol=0)
    for key in score:torch.testing.assert_close(score[key],expected[key],atol=0,rtol=0)
