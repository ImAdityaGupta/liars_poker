import pytest
import torch
from scripts.pbs18_core import Tree,game18,normalize


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_cached_teacher_resets_regrets_and_copies_new_ranges():
    from scripts.pbs18_terminal_gpu import solve_terminal
    torch.set_num_threads(1);d,t,_=game18('cuda');tree=Tree(d,t,12,1)
    cache={};torch.manual_seed(1234)
    for _ in range(3):
        x=normalize(torch.rand(4,10,device='cuda'));y=normalize(torch.rand_like(x))
        cached=solve_terminal(tree,x,y,updates=64,cache=cache)
        fresh=solve_terminal(tree,x,y,updates=64)
        # Graph allocation/alignment can move FP32 reductions by one ULP.
        # Stale regrets or root ranges would cause materially larger differences.
        torch.testing.assert_close(cached['policy'],fresh['policy'],atol=2e-7,rtol=2e-6)
        torch.testing.assert_close(cached['gap_percent'],fresh['gap_percent'],atol=2e-5,rtol=2e-6)
    assert len(cache)==1
