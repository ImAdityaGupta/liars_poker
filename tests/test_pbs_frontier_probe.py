import torch
from tests.test_pbs_block_response_service import small_search
from scripts.pbs_selective_frontier import SelectiveFrontierTree
from scripts.pbs_frontier_probe import probe_frontier_values


def test_probe_batched_and_single_root_agree():
    s=small_search();s.net.zero_residual=True
    tree=SelectiveFrontierTree(s.d,s.t,0,0)
    x=torch.tensor([[.2,.3,.5]]);y=torch.tensor([[.4,.1,.5]])
    a=probe_frontier_values(tree,tree.uniform,x,y,s.net,updates=4,batch=1)
    b=probe_frontier_values(tree,tree.uniform,x,y,s.net,updates=4,batch=16)
    for field in ('probe','probe_cf'):
        torch.testing.assert_close(a[field],b[field],atol=1e-7,rtol=2e-5)
        assert bool(torch.isfinite(a[field]).all() & (a[field]>=0).all())
