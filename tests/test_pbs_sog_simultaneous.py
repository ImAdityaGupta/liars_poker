import torch
from scripts.pbs_gsg_search import GSGTree
from scripts.pbs_sog import SOGEngine,ResolveSummary
from scripts.pbs_sog_simultaneous import SimultaneousEngine,SimultaneousSearch
from tests.test_pbs_sog import toy,recursive_pair

@torch.no_grad()
def test_simultaneous_one_update_uses_old_policy_for_both_players():
    d,t,x,y=toy();tree=GSGTree(3,-1,0,'cpu',4)
    e=SimultaneousEngine(tree,d,t,graph=False);e.configure(x,y)
    old=[p.clone() for p in e.p];reach=e.reaches(old,x,y)
    expected=[e.backup(old,reach,s,None)[0][:,0].clone() for s in (0,1)]
    e.advance(1)
    for s in (0,1):torch.testing.assert_close(e.value_sum[s],expected[s])
    total=(expected[0]*x).sum()+(expected[1]*y).sum()
    assert abs(float(total))<1e-12

@torch.no_grad()
def test_simultaneous_terminal_convergence_and_value_enumeration():
    d,t,x,y=toy();tree=GSGTree(3,-1,0,'cpu',4)
    e=SimultaneousEngine(tree,d,t,graph=False);e.configure(x,y);e.advance(1000)
    p,reach,v,br=e.inspect();joint=(x@d*y).sum()
    gap=sum((br[s][:,0]*(x,y)[s]).sum() for s in (0,1))/joint
    assert float(gap)<.025
    exact=d.new_tensor([[recursive_pair(tree,p,t,i,j) for j in range(3)] for i in range(3)])
    torch.testing.assert_close(v[0][:,0],(d*exact*y[0]).sum(1)[None])
    torch.testing.assert_close(v[1][:,0],-(d*exact*x[0,:,None]).sum(0)[None])

@torch.no_grad()
def test_simultaneous_terminal_gadget_reference_bound():
    d,t,x,y=toy();history=1;tree=GSGTree(3,0,1,'cpu',4)
    ref=SOGEngine(tree,d,t,graph=False);ref.configure(x,y);ref.advance(400)
    _,_,_,br=ref.inspect()
    for seat in (0,1):
        own=(x,y)[seat];mass=own@(d if seat==0 else d.T)
        bound=br[1-seat][:,0]/mass
        summary=ResolveSummary(history,seat,own,bound)
        q=SimultaneousSearch(d,t,updates=1600,passes=0,graph=False).solve(history,x,y,summary=summary)
        assert float((q.br[1-seat][:,0]/mass-bound).max())<.015
