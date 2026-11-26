import pytest
import torch
from scripts.pbs_rectangular_search import PublicTree
from scripts.pbs_general_block_response import Topology
from scripts.pbs_known_opening_attack import KnownOpeningAttack


@pytest.mark.parametrize('seat',[0,1])
@pytest.mark.parametrize('k,grow',[(7,False),(7,True),(69,False)])
def test_matches_independent_hidden_draw_enumeration(seat,k,grow):
    torch.set_num_threads(1);torch.manual_seed(41171)
    tree=PublicTree(k,-1,0,'cpu',base_depth=4 if k==7 else 2,extensions=[15] if grow else [])
    h=3;d=torch.rand(h,h);d/=d.sum();truth=(torch.rand(h,h,k)>.5).double()
    ps=[tree.normalize(torch.rand(4,len(tree.seat_edges[s]),h)**2,s) for s in (0,1)]
    reach=tree.reaches(ps,torch.ones(4,h),torch.ones(4,h));weights=torch.arange(1,5).double()/10
    p=torch.zeros(4,tree.e,h);mean=torch.zeros(tree.e,h,dtype=torch.float64)
    for s in (0,1):
        es=tree.seat_edges[s];p[:,es]=ps[s]
        mean[es]=(weights[:,None,None]*reach[s][:,tree.parents[s]].double()*ps[s].double()).sum(0)
    deal=d.double()/d.double().sum();tt=truth
    if seat==1:deal=deal.T;tt=tt.transpose(0,1)
    def visit(node,w,hand):
        actor=int(tree.actors[node]);last=int(tree.lasts[node]);off=int(tree.offsets[node]);degree=int(tree.degrees[node])
        if degree==0:
            assert actor!=seat
            return float((w*(1-tt[:,hand,last])[None]).sum())
        vals=[]
        for e in range(off,off+degree):
            col=int(tree.column[e]);child=int(tree.child[e])
            if actor!=seat and col>0 and tree.degrees[child]==0:continue
            z=w*p[:,e].double() if actor==seat else w
            if col==0:val=float((z*(tt[:,hand,last] if actor==seat else 1-tt[:,hand,last])[None]).sum())
            else:val=visit(child,z,hand)
            vals.append(val)
        return sum(vals) if actor==seat else max(vals)
    exact=sum(visit(0,weights[:,None]*deal[:,hand][None],hand) for hand in range(h))
    actual=KnownOpeningAttack(Topology(tree),mean,d,truth,seat,chunk=11).solve()
    assert actual['attacker_win']==pytest.approx(exact,abs=3e-8)
