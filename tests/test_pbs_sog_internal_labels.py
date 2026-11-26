import torch
import pytest
from scripts.pbs_gsg_search import GSGTree
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
from scripts.pbs_sog_explicit_choice import ExplicitChoiceEngine
from scripts.pbs_sog import Solution
from scripts.pbs_sog_internal_labels import interior_candidates,inherited_tree


@torch.no_grad()
@pytest.mark.parametrize('mask',[3,5])
def test_interior_values_match_independent_remaining_game_enumeration(mask):
    torch.manual_seed(823);h=3;k=5
    d=torch.rand(h,h,dtype=torch.float64);d=(d+d.T)/2
    t=torch.rand(h,h,k,dtype=d.dtype);t=((t+t.transpose(0,1))>1).to(d)
    x=torch.rand(1,h,dtype=d.dtype);x/=x.sum();y=torch.rand_like(x);y/=y.sum()
    net=ChoiceMatrixValue(d,t);net.correction.normal_(std=.7);net.prepare()
    tr=GSGTree(k,-1,0,'cpu',2,(mask,));e=ExplicitChoiceEngine(tr,d,t,net=net,graph=False)
    e.configure(x,y);e.advance(64);q=Solution(e,0,None);q.metrics={}
    rows,_=interior_candidates(q,gap_limit=3,reach_limit=0)
    row=next(r for r in rows if r['history']==mask);n=row['node'];cp=e.choice_average();bound={v:i for i,v in enumerate(tr.boundary.tolist())}
    def value(i,j,node):
        actor=int(tr.actors[node]);last=int(tr.lasts[node])
        if node in bound:
            probs=cp[bound[node],:,i if actor==0 else j]
            call=net.call_utility[last];learned=(call+net.correction[last]).clamp(-1,1)
            return float(probs[0]*call[i,j]+probs[1]*learned[i,j]) if actor==0 else -float(probs[0]*call[j,i]+probs[1]*learned[j,i])
        answer=0.
        for edge in range(int(tr.offsets[node]),int(tr.offsets[node]+tr.degrees[node])):
            p=float(q.p[actor][0,int(tr.local[edge]),i if actor==0 else j]);column=int(tr.column[edge])
            v=(1-2*float(t[i,j,last]))*(1-2*actor) if column==0 else value(i,j,int(tr.child[edge]))
            answer+=p*v
        return answer
    payoff=d.new_tensor([[value(i,j,n) for j in range(h)] for i in range(h)])
    xx,yy=row['x'],row['y']
    torch.testing.assert_close(row['v0'],(d*payoff*yy[None]).sum(1)/(yy@d.T))
    torch.testing.assert_close(row['v1'],-(d*payoff*xx[:,None]).sum(0)/(xx@d))
    sub=inherited_tree(tr,n)
    shift=mask.bit_length()
    old_children={m for m in tr.masks if m&mask==mask and not ((m^mask)&((1<<shift)-1))}
    assert {mask|(m<<shift) for m in sub.masks}==old_children
