"""Independent full-tree checks for the matched depth-limited oracle handoff."""
import pytest
import torch
from scripts.pbs18_core import Tree,game18,normalize
from scripts.pbs18_matched_oracle import MatchedOracle


@pytest.mark.parametrize('last,actor', [(-1,0),(12,1)])
def test_stitching_and_counterfactual_leaf_values(last,actor):
    torch.set_num_threads(1);torch.manual_seed(133)
    d,t,_=game18()
    if last==-1:t=t[:,:,:5]
    full=Tree(d,t,last,actor);trunk=Tree(d,t,last,actor,depth=2)
    oracle=MatchedOracle(full,trunk,tolerance=201)
    # Fixed arbitrary continuations make value agreement an arithmetic test,
    # independent of whether an optimization happened to converge.
    def fixed(tree,x,y,updates):
        policy=tree.normalize_strategy(torch.rand(len(x),tree.e,tree.h)+.01)
        return dict(policy=policy,**tree.evaluate(policy,x,y))
    oracle.terminal_solve=fixed
    opening=trunk.normalize_strategy(torch.rand_like(trunk.uniform)+.01)
    x=normalize(torch.rand(1,10));y=normalize(torch.rand(1,10))
    x[0,:4]=0;x=normalize(x)
    complete,values=oracle.extend(opening,x,y)
    torch.testing.assert_close(complete[:,oracle.trunk_edges],opening)
    torch.testing.assert_close(full.normalize_strategy(complete),complete)
    full_reach=full.reaches(complete,x,y)
    lookup={m:i for i,m in enumerate(full.masks)}
    nodes=torch.tensor([lookup[trunk.masks[i]] for i in trunk.boundary.tolist()])
    for seat in (0,1):
        br,_=full.backup(complete,full_reach,br=seat)
        mass=full_reach[1-seat][0,nodes]@(d.T if seat==0 else d)
        torch.testing.assert_close(br[seat][0,nodes]/mass,values[seat],atol=2e-6,rtol=2e-5)
    assert oracle.calls==1
    again,_=oracle.extend(opening,x,y)
    assert oracle.hits==1
    torch.testing.assert_close(again,complete,rtol=0,atol=0)


def test_oracle_rejects_uncertified_teacher():
    torch.set_num_threads(1)
    d,t,_=game18();full=Tree(d,t,12,0);trunk=Tree(d,t,12,0,depth=2)
    oracle=MatchedOracle(full,trunk,updates=1,max_updates=1,tolerance=-1)
    x=torch.full((1,10),.1)
    with pytest.raises(RuntimeError,match='exceeds'):
        oracle.extend(trunk.uniform,x,x)
