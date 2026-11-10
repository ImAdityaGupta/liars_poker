import torch
from scripts.pbs18_core import Tree,game18,normalize
from scripts.pbs18_hidden import hidden_seed_mixture

torch.set_num_threads(1)


def test_private_mixture_matches_explicit_seed_expectation_against_fixed_opponent():
    torch.manual_seed(127);d,t,_=game18();tree=Tree(d,t,12,0)
    policies=[tree.normalize_strategy(torch.rand(1,tree.e,tree.h)**4) for _ in range(3)]
    weights=[.2,.3,.5]
    mixed=hidden_seed_mixture(tree,policies,weights)
    opponent=tree.normalize_strategy(torch.rand_like(mixed)**2)
    x=normalize(torch.rand(1,tree.h));y=normalize(torch.rand(1,tree.h))
    for seat in (0,1):
        mask=(tree.actors[tree.parent]==seat)[None,:,None]
        expected=sum(w*tree.evaluate(torch.where(mask,p,opponent),x,y)['ev'] for p,w in zip(policies,weights))
        got=tree.evaluate(torch.where(mask,mixed,opponent),x,y)['ev']
        torch.testing.assert_close(got,expected,rtol=1e-5,atol=1e-7)
    # Independent private seeds: pairwise expectation, not a shared seed.
    expected=0
    mask=(tree.actors[tree.parent]==0)[None,:,None]
    for a,wa in zip(policies,weights):
        for b,wb in zip(policies,weights):
            expected+=wa*wb*tree.evaluate(torch.where(mask,a,b),x,y)['ev']
    torch.testing.assert_close(tree.evaluate(mixed,x,y)['ev'],expected,rtol=1e-5,atol=1e-7)


def test_hidden_seed_br_bound_and_posterior_is_not_uniform():
    torch.manual_seed(128);d,t,_=game18();tree=Tree(d,t,12,0)
    policies=[tree.normalize_strategy(torch.rand(1,tree.e,tree.h)**8) for _ in range(3)]
    mixed=hidden_seed_mixture(tree,policies,[1,1,1]);naive=sum(policies)/3
    assert float((mixed-naive).abs().max())>.1
    x=normalize(torch.rand(1,tree.h));y=normalize(torch.rand(1,tree.h))
    ev=tree.evaluate(mixed,x,y)
    separate=[tree.evaluate(p,x,y) for p in policies]
    for seat in ('p1_win','p2_win'):
        assert float(ev[seat])>=sum(float(z[seat]) for z in separate)/3-1e-4
    torch.testing.assert_close(hidden_seed_mixture(tree,[policies[0]],[1]),policies[0],rtol=2e-5,atol=1e-7)
