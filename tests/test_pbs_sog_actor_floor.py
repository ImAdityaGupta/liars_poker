import torch
from scripts.pbs55_bounded_value import bounded_heads
from scripts.pbs_sog_learning_lab import enforce_actor_call_floor

def test_call_floor_keeps_bounds_zero_sum_and_legal_call():
    torch.manual_seed(31)
    m0=torch.rand(31,11,dtype=torch.float64);m0/=m0.sum(1,keepdim=True)
    m1=torch.rand_like(m0);m1/=m1.sum(1,keepdim=True)
    values=bounded_heads(torch.randn_like(m0)*2,torch.randn_like(m1)*2,m0,m1)
    baseline=bounded_heads(torch.randn_like(m0),torch.randn_like(m1),m0,m1)
    for actor in (0,1):
        v=enforce_actor_call_floor(values,baseline,(m0,m1),actor)
        assert v[actor].ge(baseline[actor]).all()
        assert all(z.abs().max()<=1+1e-12 for z in v)
        torch.testing.assert_close((v[0]*m0).sum(1)+(v[1]*m1).sum(1),torch.zeros(31,dtype=torch.float64),atol=1e-12,rtol=0)
        same=enforce_actor_call_floor(v,baseline,(m0,m1),actor)
        for a,b in zip(v,same):torch.testing.assert_close(a,b,rtol=0,atol=1e-12)

def test_call_floor_handles_saturated_other_head_without_nans():
    m=torch.ones(3,5,dtype=torch.float64)/5
    values=(torch.ones_like(m),-torch.ones_like(m))
    out=enforce_actor_call_floor(values,values,(m,m),0)
    for a,b in zip(values,out):torch.testing.assert_close(a,b,rtol=0,atol=0)

def test_float_roundoff_does_not_flip_unreached_counterfactual_hands():
    # Other player is certainly losing on its posterior, but its off-support
    # hand has value +1. A 1-ulp actor correction must not flip that hand.
    m=torch.tensor([[1.,0.]])
    values=(torch.tensor([[-1.,1.]]),torch.tensor([[1.-2**-24,1.]]))
    baseline=(values[0],torch.ones_like(m))
    out=enforce_actor_call_floor(values,baseline,(m,m),1)
    torch.testing.assert_close(out[0],values[0],rtol=0,atol=0)
    torch.testing.assert_close(out[1],baseline[1],rtol=0,atol=0)
    assert abs(float((out[0]*m).sum()+(out[1]*m).sum()))<=1e-6

def test_call_roundoff_cannot_exceed_utility_bounds():
    m=torch.tensor([[1.,0.]])
    values=(torch.ones_like(m),-torch.ones_like(m))
    baseline=(torch.ones_like(m)+2**-23,-torch.ones_like(m))
    out=enforce_actor_call_floor(values,baseline,(m,m),0)
    assert all(v.abs().max()<=1 for v in out)
