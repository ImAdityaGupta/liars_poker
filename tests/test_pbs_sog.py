import pytest
import torch
from scripts.pbs_gsg_search import GSGTree
from scripts.pbs_sog import SOGEngine,SOGSearch,transfer_growth,ResolveSummary


def toy(device='cpu',dtype=torch.float64):
    torch.set_num_threads(1);torch.manual_seed(7)
    d=torch.tensor([[1.,2.,0.],[2.,1.,1.],[0.,1.,3.]],device=device,dtype=dtype)
    t=torch.tensor([[[1,0,0],[1,1,0],[0,0,0]],[[1,1,0],[1,0,1],[1,1,1]],
                    [[0,0,0],[1,1,1],[0,1,1]]],device=device,dtype=dtype)
    x=d.new_tensor([[.2,.3,.5]]);y=d.new_tensor([[.4,.5,.1]])
    return d,t,x,y


def recursive_pair(tree,p,truth,i,j,node=0):
    """Independent scalar extensive-form expectation, P1 centered payoff."""
    actor=int(tree.actors[node]);out=0.
    for edge in range(int(tree.offsets[node]),int(tree.offsets[node]+tree.degrees[node])):
        col=int(tree.column[edge]);prob=float(p[actor][0,int(tree.local[edge]),i if actor==0 else j])
        if col==0:v=(2*float(truth[i,j,int(tree.lasts[node])])-1)*(1 if actor==1 else -1)
        else:v=recursive_pair(tree,p,truth,i,j,int(tree.child[edge]))
        out+=prob*v
    return out


@torch.no_grad()
def test_terminal_values_match_independent_enumeration():
    d,t,x,y=toy();tree=GSGTree(3,-1,0,'cpu',4)
    e=SOGEngine(tree,d,t,graph=False);e.configure(x,y);e.advance(80)
    p,reach,v,br=e.inspect()
    exact=d.new_tensor([[recursive_pair(tree,p,t,i,j) for j in range(3)] for i in range(3)])
    torch.testing.assert_close(v[0][:,0],(d*exact*y[0]).sum(1)[None])
    torch.testing.assert_close(v[1][:,0],-(d*exact*x[0,:,None]).sum(0)[None])
    assert all(bool((br[s][:,0]>=v[s][:,0]-1e-10).all()) for s in (0,1))


@torch.no_grad()
@pytest.mark.parametrize('protected',[0,1])
def test_gadget_terminal_safety_against_exact_br(protected):
    d,t,x,y=toy();history=1;tree=GSGTree(3,0,1,'cpu',4)
    ref=SOGEngine(tree,d,t,graph=False);ref.configure(x,y);ref.advance(400)
    _,_,_,br=ref.inspect();own=(x,y)[protected]
    mass=own@(d if protected==0 else d.T)
    bound=br[1-protected][:,0]/mass
    summary=ResolveSummary(history,protected,own,bound)
    s=SOGSearch(d,t,updates=1200,passes=0,graph=False)
    result=s.solve(history,x,y,summary=summary)
    actual=result.br[1-protected][:,0]/mass
    # Feasible reference exists. A finite local solve may leave small regret.
    assert float((actual-bound).max())<.006
    assert bool(torch.isfinite(actual).all())


@torch.no_grad()
@pytest.mark.parametrize('protected',[0,1])
def test_gadget_follow_reach_and_average(protected):
    d,t,x,y=toy();tree=GSGTree(3,0,1,'cpu',4)
    e=SOGEngine(tree,d,t,protected=protected,graph=False)
    e.configure(x,y,torch.ones_like(x)*.1)
    e.gadget_p[:,1]=d.new_tensor([.1,.3,.8]);e.gadget_p[:,0]=1-e.gadget_p[:,1]
    expected=e.gadget_p.clone();oldp=[v.clone() for v in e.p]
    reach=e.reaches(e.p,*e.ones);e.advance(1)
    for seat in (0,1):
        factor=expected[:,1,None,:] if seat!=protected else 1.
        torch.testing.assert_close(e.sums[seat],reach[seat][:,tree.parents[seat]]*oldp[seat]*factor)


@torch.no_grad()
def test_growth_retains_regrets_and_resets_average():
    d,t,x,y=toy();a=SOGEngine(GSGTree(3,-1,0,'cpu',2),d,t,graph=False)
    a.configure(x,y);a.advance(9)
    b=SOGEngine(GSGTree(3,-1,0,'cpu',2,[3]),d,t,graph=False);b.configure(x,y)
    transfer_growth(a,b)
    for seat in (0,1):
        lookup={(b.tree.masks[int(b.tree.parent[e])],int(b.tree.column[e])):i for i,e in enumerate(b.tree.seat_edges[seat])}
        for i,e in enumerate(a.tree.seat_edges[seat]):
            j=lookup[a.tree.masks[int(a.tree.parent[e])],int(a.tree.column[e])]
            torch.testing.assert_close(a.reg[seat][:,i],b.reg[seat][:,j])
        assert float(b.sums[seat].abs().sum())==0


@torch.no_grad()
def test_batch_matches_single_and_repeats():
    d,t,x,y=toy();s=SOGSearch(d,t,updates=80,passes=0,graph=False)
    a=s.solve(0,x,y);b=s.solve(0,x.repeat(3,1),y.repeat(3,1))
    for seat in (0,1):
        torch.testing.assert_close(b.p[seat],a.p[seat].expand_as(b.p[seat]))
    c=s.solve(0,x,y);torch.testing.assert_close(a.rows(0),c.rows(0))


@torch.no_grad()
def test_cuda_graph_matches_eager():
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    d,t,x,y=toy('cuda');tree=GSGTree(3,0,1,'cuda',4);out=[]
    for graph in (False,True):
        e=SOGEngine(tree,d,t,protected=0,graph=graph);e.compile(x,y,torch.zeros_like(x));e.advance(64)
        out.append([v.clone() for v in (*e.p,*e.sums,e.gadget_p,e.gadget_sum)]);e.close()
    for a,b in zip(*out):torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-10)


@torch.no_grad()
def test_fused_leaf_matches_grouped_neural_values():
    from scripts.pbs18_core import game18
    from scripts.pbs_fixed_seat import SeatValue
    d,t,c=game18('cpu');d,t,c=d.double(),t.double(),c.double()
    net=SeatValue(d,t,c,width=16).double().eval()
    net.trunk[-1].weight.normal_(0,.01)
    for actor in (0,1):
        tree=GSGTree(t.shape[-1],12,actor,'cpu',2)
        x=torch.rand(2,len(d),dtype=d.dtype);x/=x.sum(1,keepdim=True)
        y=torch.rand_like(x);y/=y.sum(1,keepdim=True);out=[]
        for fused in (False,True):
            e=SOGEngine(tree,d,t,2,net=net,graph=False,fused_leaf=fused)
            e.configure(x,y);e.advance(12);out.append([z.clone() for z in e.reg])
        for a,b in zip(*out):torch.testing.assert_close(a,b,atol=1e-10,rtol=1e-8)


@torch.no_grad()
def test_actual_policy_siblings_share_solve():
    from scripts.pbs_sog import SOGPolicy
    d,t,x,y=toy();s=SOGSearch(d,t,updates=80,graph=False,passes=0)
    opening=s.solve(0,x,y);p=SOGPolicy(s,0,opening)
    got=p.tensor_probabilities([3,5],0)
    assert p.solves==1
    torch.testing.assert_close(got.sum(-1),torch.ones_like(got[:,:,0]))
    repeat=p.tensor_probabilities([5,3],0)
    torch.testing.assert_close(got,repeat.flip(0));assert p.solves==1


@torch.no_grad()
@pytest.mark.parametrize('seat',[0,1])
def test_actual_d1_matches_scalar_hand_enumeration(seat):
    import numpy as np
    from scripts.pbs_sog import SOGPolicy
    from scripts.pbs_sog_evaluation import ActualD1
    d,t,x,y=toy();s=SOGSearch(d,t,updates=50,passes=0,graph=False)
    opening=s.solve(0,x,y);policy=SOGPolicy(s,seat,opening);attack=ActualD1(policy)
    history=1 if seat==0 else 0
    if seat==1:history=3  # includes defender's prior action, tests its reach
    attack.tensor_probabilities([history],1-seat)
    pop=attack.attack.population;last=history.bit_length()-1
    # Independently multiply the defender's preceding behavioral actions.
    reach=np.ones(len(d));prefix=0
    for c in [j for j in range(3) if history>>j&1]:
        if prefix.bit_count()%2==seat:
            reach*=policy.tensor_probabilities([prefix],seat)[0,:,c+1].numpy()
        prefix|=1<<c
    np.testing.assert_allclose(pop.reaches[history],reach)
    expected=np.full((len(d),4),-np.inf)
    for own in range(len(d)):
        mass=np.array([float(d[own,other])*reach[other] for other in range(len(d))]);mass/=mass.sum()
        if last>=0:expected[own,0]=sum(mass[j]*(1-float(t[own,j,last])) for j in range(len(d)))
        for a in range(last+1,3):
            response=policy.tensor_probabilities([history|(1<<a)],seat)[0]
            total=0.
            for j in range(len(d)):
                total+=mass[j]*float(response[j,0])*float(t[own,j,a])
                for b in range(a+1,3):total+=mass[j]*float(response[j,b+1])*(1-float(t[own,j,b]))
            expected[own,a+1]=total
    np.testing.assert_allclose(attack.attack.q[history],expected,atol=1e-12)
