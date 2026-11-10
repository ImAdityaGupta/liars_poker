import torch
from scripts.pbs18_core import Tree,game18,normalize
from scripts.pbs18_cfr_avg import solve_cfr_avg


def test_extrapolation_equals_current_counterfactual_values_for_fixed_continuation():
    torch.set_num_threads(1);torch.manual_seed(1771)
    d,t,_=game18();d=d.double();t=t.double();tree=Tree(d,t,11,0,depth=3);tree.uniform=tree.uniform.double()
    x=normalize(torch.rand(2,10,dtype=torch.float64));y=normalize(torch.rand_like(x))
    average=torch.zeros((2,tree.e,10),dtype=torch.float64);prev=[None,None];wprev=0
    leaf=tree.boundary;u=(2*t[:,:,tree.lasts[leaf]].permute(2,0,1)-1)*d[None]
    if (tree.actor+tree.depth)%2==0:u=-u
    for step in range(1,11):
        p=tree.normalize_strategy(torch.rand_like(average));r=tree.reaches(p,x,y)
        own=torch.where(tree.actors[tree.parent][None,:,None]==0,r[0][:,tree.parent],r[1][:,tree.parent])
        average+=step*own*p;ar=tree.reaches(tree.normalize_strategy(average),x,y)
        cf=[torch.einsum('cij,bcj->bci',u,ar[1][:,leaf]),-torch.einsum('cij,bci->bcj',u,ar[0][:,leaf])]
        expected=[torch.einsum('cij,bcj->bci',u,r[1][:,leaf]),-torch.einsum('cij,bci->bcj',u,r[0][:,leaf])]
        for s in (0,1):
            got=cf[s] if step==1 else ((wprev+step)*cf[s]-wprev*prev[s])/step
            torch.testing.assert_close(got,expected[s],atol=1e-12,rtol=1e-10)
        prev=cf;wprev+=step


def test_cfr_avg_matches_simultaneous_cfr_with_fixed_linear_leaf_game():
    torch.set_num_threads(1);torch.manual_seed(1772)
    d,t,_=game18();d=d.double();t=t.double();tree=Tree(d,t,12,0,depth=2);tree.uniform=tree.uniform.double()
    x=normalize(torch.rand(2,10,dtype=torch.float64));y=normalize(torch.rand_like(x))
    def call(last,xx,yy,actor):
        u=(2*t[:,:,last].permute(2,0,1)-1)*d[None]*(1 if actor==1 else -1)
        m0=yy@d.T;m1=xx@d
        return (torch.einsum('bij,bj->bi',u,yy)/torch.where(m0>0,m0,1),
                -torch.einsum('bij,bi->bj',u,xx)/torch.where(m1>0,m1,1))
    p=tree.uniform.expand(2,-1,-1).clone();reg=torch.zeros_like(p);avg=torch.zeros_like(p)
    for step in range(1,13):
        r=tree.reaches(p,x,y)
        own=torch.where(tree.actors[tree.parent][None,:,None]==0,r[0][:,tree.parent],r[1][:,tree.parent])
        avg+=step*own*p
        v,q=tree.backup(p,r,model=call)
        for s in (0,1):
            mask=(tree.actors[tree.parent]==s).nonzero().flatten()
            reg[:,mask]=(reg[:,mask]+q[s][:,mask]-v[s][:,tree.parent[mask]]).clamp_min(0)
        p=tree.normalize_strategy(reg)
    # Zero-support ranges need defined counterfactual values. Here each player
    # acts once before a leaf, and all opposing root hand masses remain positive.
    got=solve_cfr_avg(tree,x,y,12,call)['policy']
    torch.testing.assert_close(got,tree.normalize_strategy(avg),atol=1e-8,rtol=1e-7)
