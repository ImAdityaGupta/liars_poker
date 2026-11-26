import torch
from scripts.pbs_sog_learning_lab import model
from scripts.screen_pbs_sog_envelope_fit import envelope_loss
from tests.test_pbs_sog import toy


def test_exact_call_heads_obey_envelope_and_penalty_backpropagates():
    d,t,x,y=toy()
    counts=d.new_tensor([[4,1,0,0,0,0],[2,2,1,0,0,0],[0,0,0,1,1,3]])
    net=model(d,t,counts,'small').to(d)
    last=torch.tensor([1,2]);actor=torch.tensor([0,1])
    x=x.expand(2,-1).clone();y=y.expand(2,-1).clone()
    exact=envelope_loss(net,last,x,y,actor,False)
    assert float(exact.detach())<1e-18
    with torch.no_grad():net.trunk[-1].weight.normal_(std=.03)
    penalty=envelope_loss(net,last,x,y,actor,True)
    assert torch.isfinite(penalty) and penalty>0
    penalty.backward()
    assert any(p.grad is not None and p.grad.abs().max()>0 for p in net.parameters())
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
