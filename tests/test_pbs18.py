import numpy as np
import torch
from scripts.pbs18_core import Tree,ValueNet,game18,normalize
torch.set_num_threads(1)


def independent_br(tree,p,x,y,seat):
    """Scalar public recursion, integrating hidden opposing hands before maximizing."""
    d=tree.d.numpy();truth=tree.t.numpy();p=p.numpy();x=x.numpy();y=y.numpy()
    rows={i:(tree.parent.cpu().numpy()==i).nonzero()[0] for i in range(tree.n)}
    def rec(node,opp):
        acting=int(tree.actors[node]);vals=[]
        for e in rows[node]:
            if tree.child[e]<0:
                u=(2*truth[:,:,int(tree.lasts[node])]-1)*(1 if acting==1 else -1)
                w=opp*(p[e] if acting!=seat else 1)
                val=(d*u)@w if seat==0 else -(w@(d*u))
            else:
                val=rec(int(tree.child[e]),opp*(p[e] if acting!=seat else 1))
            vals.append(val)
        return np.max(vals,axis=0) if acting==seat else np.sum(vals,axis=0)
    z=rec(0,y if seat==0 else x)
    return (z*(x if seat==0 else y)).sum()/(x[:,None]*d*y[None]).sum()


def test_exact_br_matches_independent_enumeration():
    torch.manual_seed(13);d,t,_=game18()
    for actor in (0,1):
        tree=Tree(d,t,14,actor)
        p=tree.normalize_strategy(torch.rand(2,tree.e,10))
        x=normalize(torch.rand(2,10));y=normalize(torch.rand(2,10))
        out=tree.evaluate(p,x,y)
        for b in range(2):
            br=[independent_br(tree,p[b],x[b],y[b],s) for s in (0,1)]
            assert abs(float(out['gap_percent'][b])-50*sum(br))<1e-4
        v=out['values']
        m0=x*(y@d.T);m1=y*(x@d)
        torch.testing.assert_close((m0*v[0]).sum(1)+(m1*v[1]).sum(1),torch.zeros(2),atol=1e-7,rtol=0)


def test_terminal_solver_converges_and_batch_matches():
    d,t,_=game18();torch.manual_seed(14)
    x=normalize(torch.rand(2,10));y=normalize(torch.rand(2,10))
    tree=Tree(d,t,15,0);out=tree.solve(x,y,updates=80)
    assert float(out['gap_percent'].max())<.2
    for i in range(2):
        one=tree.solve(x[i:i+1],y[i:i+1],updates=80)
        torch.testing.assert_close(one['policy'][0],out['policy'][i],atol=1e-5,rtol=1e-4)


def test_boundary_exact_oracle_and_reach_scaling():
    d,t,c=game18();tree=Tree(d,t,14,0,depth=1)
    x=normalize(torch.rand(2,10));y=normalize(torch.rand(2,10))
    def oracle(last,x,y,actor):
        out=[torch.empty_like(x),torch.empty_like(y)]
        for l in last.unique().tolist():
            mask=last==l;full=Tree(d,t,l,actor)
            val=full.solve(x[mask],y[mask],updates=32)['values']
            for s in (0,1):out[s][mask]=val[s]
        return out
    a=tree.solve(x,y,updates=3,model=oracle)
    b=tree.solve(7*x,3*y,updates=3,model=oracle)
    torch.testing.assert_close(a['policy'],b['policy'],atol=1e-5,rtol=1e-4)
    torch.testing.assert_close(a['values'][0],b['values'][0],atol=1e-5,rtol=1e-4)


def test_network_features_and_consistency():
    d,t,c=game18();torch.manual_seed(1)
    x=normalize(torch.rand(3,10));y=normalize(torch.rand(3,10));last=torch.tensor([10,15,17])
    for residual in (False,True):
        net=ValueNet(d,t,c,width=32,residual=residual)
        for actor in (0,1):
            v=net(last,x,y,actor);m0,m1=net.marginals(x,y)
            torch.testing.assert_close((v[0]*m0).sum(1)+(v[1]*m1).sum(1),torch.zeros(3),atol=2e-7,rtol=0)
            terminal=Tree(d,t,17,actor).solve(x[2:],y[2:],updates=1)['values']
            for s in (0,1):torch.testing.assert_close(v[s][2],terminal[s][0],atol=1e-6,rtol=1e-5)
        sum(z.square().mean() for z in v).backward()
        assert all(p.grad is not None for p in net.parameters())
