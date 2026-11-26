import pytest
import torch
from scripts.pbs_gsg_search import GSGTree
from scripts.pbs_large_tree import LargeTree
torch.set_num_threads(1)

@pytest.mark.parametrize('last,actor,depth,extensions',[(-1,0,4,()),(-1,1,2,(3,)),(3,0,2,(3,15)),(5,1,4,())])
def test_identical_topology(last,actor,depth,extensions):
    a=GSGTree(12,last,actor,'cpu',depth,extensions)
    b=LargeTree(12,last,actor,'cpu',depth,extensions)
    assert a.masks==b.masks and (a.e,a.n,a.depth)==(b.e,b.n,b.depth)
    for name in ('lasts','actors','parent','child','column','boundary','degrees','offsets','local'):
        assert torch.equal(getattr(a,name),getattr(b,name))
    for name in ('seat_edges','parents','anchor','decision_nodes','decision_parent'):
        for x,y in zip(getattr(a,name),getattr(b,name)):assert torch.equal(x,y)
    for x,y in zip(a.levels,b.levels):
        assert x['actor']==y['actor']
        for key in ('edges','raises','nodes','local','raise_local','active_nodes'):assert torch.equal(x[key],y[key])
        assert len(x['calls'])==len(y['calls'])
        for (cx,xx),(cy,yy) in zip(x['calls'],y['calls']):assert cx==cy and torch.equal(xx,yy)

@torch.no_grad()
def test_identical_regret_transfer():
    from tests.test_pbs_five_search import game
    from scripts.pbs_large_choice import LargeChoiceEngine
    from scripts.run_pbs_five_search import transfer_fast
    from scripts.pbs_large_growth import transfer_large
    d,t,x,y,net=game('cpu')
    old=LargeChoiceEngine(LargeTree(8,-1,0,'cpu',2),d,t,net=net,graph=False)
    old.configure(x,y);old.advance(24)
    targets=[]
    for fn in (transfer_fast,transfer_large):
        new=LargeChoiceEngine(LargeTree(8,-1,0,'cpu',2,(3,15)),d,t,net=net,graph=False)
        new.configure(x,y);fn(old,new);targets.append(new)
    for name in ('p','reg','sums'):
        for a,b in zip(getattr(targets[0],name),getattr(targets[1],name)):
            assert torch.equal(a,b)
