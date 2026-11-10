import pytest
import torch
from scripts.pbs18_core import Tree,game18,normalize


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_positive_tiny_reaches_still_make_normalized_policies(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    d,t,_=game18(device);tree=Tree(d,t,13,0)
    torch.manual_seed(777)
    q=torch.rand((1,tree.e,tree.h),device=device)+.1
    expected=tree.normalize_strategy(q)
    got=tree.normalize_strategy(q*1e-35)
    torch.testing.assert_close(got,expected,rtol=2e-5,atol=2e-6)
    sums=torch.zeros((1,tree.n,tree.h),device=device)
    sums.index_add_(1,tree.parent,got)
    torch.testing.assert_close(sums,torch.ones_like(sums),rtol=1e-6,atol=1e-6)
    zero=tree.normalize_strategy(torch.zeros_like(q))
    torch.testing.assert_close(zero,tree.uniform)
    x=torch.tensor([[1e-35,2e-35],[0,0]],device=device)
    torch.testing.assert_close(normalize(x),torch.tensor([[1/3,2/3],[0,0]],device=device))
