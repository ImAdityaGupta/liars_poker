import torch
from tests.test_pbs_sog import toy
from scripts.pbs_gsg_search import GSGTree
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
from scripts.pbs_sog_explicit_choice import ExplicitChoiceEngine
from scripts.pbs_sog_counterfactual_choice import CounterfactualChoiceEngine


@torch.no_grad()
def test_relative_frontier_average_agrees_on_positive_incoming_support():
    d,t,x,y=toy();net=ChoiceMatrixValue(d,t);net.correction.normal_(std=.7);net.prepare()
    tree=GSGTree(3,-1,0,'cpu',2);out=[]
    for cls in (ExplicitChoiceEngine,CounterfactualChoiceEngine):
        e=cls(tree,d,t,net=net,graph=False);e.configure(x,y);e.advance(128)
        out.append([e.choice_average().clone(),*e.inspect()[2]])
    for a,b in zip(*out):torch.testing.assert_close(a,b,rtol=1e-10,atol=1e-12)


@torch.no_grad()
def test_zero_root_hand_retains_counterfactual_frontier_strategy():
    d,t,x,y=toy();x[0,1]=0;net=ChoiceMatrixValue(d,t)
    # Make continue strictly better than CALL at at least some frontiers.
    net.correction.fill_(1.);net.prepare();tree=GSGTree(3,-1,0,'cpu',2);out=[]
    for cls in (ExplicitChoiceEngine,CounterfactualChoiceEngine):
        e=cls(tree,d,t,net=net,graph=False);e.configure(x,y);e.advance(128)
        out.append((e.choice_average().clone(),e.choice_sum.clone(),e.inspect()[2]))
    torch.testing.assert_close(out[0][0][:,:,1],torch.full_like(out[0][0][:,:,1],.5))
    assert out[1][1][:,:,1].sum()>0
    # Changing off-support behavior cannot change either player's actual
    # ex-ante payoff or opponent's counterfactual values on this fixed tree.
    torch.testing.assert_close(out[0][2][1],out[1][2][1],rtol=1e-10,atol=1e-12)
    torch.testing.assert_close((out[0][2][0][:,0]*x).sum(),(out[1][2][0][:,0]*x).sum(),rtol=1e-10,atol=1e-12)
