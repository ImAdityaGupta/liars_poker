import torch
from scripts.pbs18_core import Tree,game18,normalize
from scripts.run_pbs18_bootstrap import project_targets,search_targets


def test_bootstrap_projection_preserves_zero_sum_and_payoff_bounds():
    torch.set_num_threads(1);torch.manual_seed(987)
    d,_,_=game18();x=normalize(torch.rand(7,10));y=normalize(torch.rand(7,10))
    values=[3*torch.randn_like(x),3*torch.randn_like(y)]
    projected,clipped=project_targets(d,x,y,values)
    marg=[normalize(x*(y@d.T)),normalize(y*(x@d))]
    residual=sum((projected[s]*marg[s]).sum(1) for s in (0,1))
    torch.testing.assert_close(residual,torch.zeros_like(residual),atol=2e-7,rtol=0)
    assert all(float(v.abs().max())<=1.000001 for v in projected)
    assert 0<=clipped<=1


def test_search_target_uses_weighted_iterate_root_values():
    torch.set_num_threads(1);torch.manual_seed(988)
    d,t,_=game18();tree=Tree(d,t,12,0,depth=2)
    x=normalize(torch.rand(2,10));y=normalize(torch.rand(2,10))
    def zero(last,x,y,actor):return torch.zeros_like(x),torch.zeros_like(y)
    total=[torch.zeros_like(x),torch.zeros_like(y)]
    def observe(it,policy,reach):
        value,_=tree.backup(policy,reach,model=zero)
        for seat,mass in enumerate((y@d.T,x@d)):
            total[seat].add_(it*value[seat][:,0]/mass)
    solved=tree.solve(x,y,updates=8,model=zero,observer=observe,observe_every=1,graph=False)
    expected=[z/36 for z in total]
    for a,b in zip(solved['values'],expected):torch.testing.assert_close(a,b)
    actual,gap,_=search_targets(tree,zero,x,y,8)
    expected,_=project_targets(d,x,y,expected)
    for a,b in zip(actual,expected):torch.testing.assert_close(a,b)
    assert bool((gap==-1).all())  # Never label a bootstrapped target as an exact gap.
