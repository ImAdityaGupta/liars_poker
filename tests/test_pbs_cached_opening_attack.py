from types import SimpleNamespace
import pytest
import torch
from scripts.pbs_rectangular_search import PublicTree
from scripts.pbs_cached_opening_attack import CachedOpeningAttack


@pytest.mark.parametrize('seat',[0,1])
@pytest.mark.parametrize('grow',[False,True])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('device',['cpu']+(['cuda'] if torch.cuda.is_available() else []))
def test_matches_independent_information_set_recursion(seat,grow,dtype,device):
    torch.set_num_threads(1);torch.manual_seed(123)
    tr=PublicTree(7,-1,0,'cpu',base_depth=4,extensions=[15] if grow else [])
    hands=3;d=torch.rand(hands,hands,dtype=torch.float64);d/=d.sum()
    truth=(torch.rand(hands,hands,7)>.5).double()
    ps=[tr.normalize(torch.rand(1,len(tr.seat_edges[s]),hands)**2,s) for s in (0,1)]
    plan=SimpleNamespace(history=0,index=dict(zip(tr.masks,range(tr.n))),degrees=tr.degrees,
                         columns=tr.column,local=tr.local,p=ps)
    model=CachedOpeningAttack(plan,d.to(device),truth.to(device),seat,chunk=11,dtype=dtype)
    result=model.solve()
    pp=model.p.double().cpu();deal=d if seat==0 else d.T;tt=truth if seat==0 else truth.transpose(0,1)
    def recurse(node,weights,hand,follow=False):
        actor=int(tr.actors[node]);last=int(tr.lasts[node]);off=int(tr.offsets[node]);deg=int(tr.degrees[node])
        if deg==0:
            assert actor!=seat
            return float((weights*(1-tt[:,hand,last])).sum())
        vals=[]
        for e in range(off,off+deg):
            col=int(tr.column[e]);child=int(tr.child[e])
            if actor!=seat and col>0 and tr.degrees[child]==0:continue
            w=weights*pp[int(tr.local[e])] if actor==seat else weights
            v=float((w*(tt[:,hand,last] if actor==seat else 1-tt[:,hand,last])).sum()) if col==0 else recurse(child,w,hand,follow)
            if follow and actor!=seat and col!=model.actions[node,hand]:continue
            vals.append(v)
        assert vals
        return sum(vals) if actor==seat or follow else max(vals)
    exact=sum(recurse(0,deal[:,h],h) for h in range(hands))
    played=sum(recurse(0,deal[:,h],h,True) for h in range(hands))
    assert result['attacker_win']==pytest.approx(exact,abs=2e-7)
    assert played==pytest.approx(exact,abs=2e-7)


def test_long_history_masks():
    tr=PublicTree(69,-1,0,'cpu',base_depth=2)
    ps=[tr.normalize(torch.ones(1,len(tr.seat_edges[s]),2),s) for s in (0,1)]
    plan=SimpleNamespace(history=0,index=dict(zip(tr.masks,range(tr.n))),degrees=tr.degrees,
                        columns=tr.column,local=tr.local,p=ps)
    m=CachedOpeningAttack(plan,torch.ones(2,2),torch.zeros(2,2,69),1)
    assert 1<<68 in m.masks
    # Opening at the lowest claim: the uniform defender CALLs with 1/69;
    # all its raises are false and are then called by the attacker.
    assert m.solve()['attacker_win']==pytest.approx(68/69,abs=3e-7)
