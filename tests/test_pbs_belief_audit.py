import pytest
import torch
from scripts.pbs_belief_audit import factor_scoring_joint


def test_factor_recovers_compatible_sparse_likelihoods():
    d=torch.tensor([[1.,2.,0.],[2.,1.,4.],[0.,4.,2.]],dtype=torch.float64)
    x=torch.tensor([.0,.3,.7]);y=torch.tensor([.2,.8,.0])
    j=x[:,None]*d*y[None];j/=j.sum()
    a,b,error=factor_scoring_joint(d,j)
    got=a.T*d*b;got/=got.sum()
    torch.testing.assert_close(got,j,atol=1e-10,rtol=1e-9)


def test_nonfactorable_joint_is_rejected():
    with pytest.raises(ValueError):
        factor_scoring_joint(torch.ones(2,2),torch.tensor([[.4,.1],[.1,.4]]),steps=100)
