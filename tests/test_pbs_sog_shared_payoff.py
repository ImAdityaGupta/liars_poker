import torch
from scripts.pbs_sog_shared_payoff import SharedPayoff


def test_compiled_shared_payoff_matches_both_heads_and_gradients():
    torch.manual_seed(923);d=torch.rand(3,3,dtype=torch.float64);d=(d+d.T)/2;d/=d.sum()
    t=torch.randint(2,(3,3,4)).to(d);t=torch.maximum(t,t.transpose(0,1))
    c=d.new_tensor([[0,2],[1,1],[2,0]])
    net=SharedPayoff(d,t,c,torch.eye(4,dtype=d.dtype),width=5)
    with torch.no_grad():net.out.weight.normal_(std=.4)
    x=torch.rand(2,3,dtype=d.dtype);x/=x.sum(1,keepdim=True)
    y=torch.rand_like(x);y/=y.sum(1,keepdim=True);last=torch.tensor([1,3]);actor=torch.tensor([0,1])
    value=net.predict(last,x,y,actor)
    compiled=net.compiled(t)
    torch.testing.assert_close(value,compiled.predict(last,x,y,actor),rtol=0,atol=0)
    m=torch.cat((x*(y@d.T),y*(x@d)),1)
    torch.testing.assert_close((m*value).sum(1),torch.zeros(2,dtype=d.dtype),rtol=0,atol=1e-14)
    loss=(net.predict(last,x,y,actor,bounded=False)*torch.randn_like(value)).sum()
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
