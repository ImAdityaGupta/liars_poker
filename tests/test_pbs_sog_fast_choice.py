import pytest
import torch
from tests.test_pbs_sog import toy
from scripts.pbs_gsg_search import GSGTree
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
from scripts.pbs_sog_explicit_choice import ExplicitChoiceEngine
from scripts.pbs_sog_fast_choice import FastExplicitChoiceEngine


@torch.no_grad()
@pytest.mark.parametrize('actor',[0,1])
@pytest.mark.parametrize('gadget',[False,True])
def test_skipped_unused_actor_values_preserve_entire_solve(actor,gadget):
    d,t,x,y=toy();net=ChoiceMatrixValue(d,t);net.correction.normal_(std=.8);net.prepare()
    tree=GSGTree(3,-1,actor,'cpu',2);results=[]
    for cls in (ExplicitChoiceEngine,FastExplicitChoiceEngine):
        e=cls(tree,d,t,net=net,graph=False,protected=actor if gadget else None)
        e.configure(x,y,x.new_full(x.shape,.1) if gadget else None);e.advance(128)
        results.append([z.clone() for z in (*e.p,*e.reg,e.choice_p,e.choice_reg,e.choice_sum,*e.inspect()[2],*e.inspect()[3])])
    for a,b in zip(*results):torch.testing.assert_close(a,b,rtol=0,atol=0)
