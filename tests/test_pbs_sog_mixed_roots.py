import pytest
import torch
from scripts.pbs_gsg_search import GSGTree
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
from scripts.pbs_sog_explicit_choice import ExplicitChoiceEngine
from scripts.pbs_sog_mixed_roots import MixedRootChoiceEngine,matching_extensions


@torch.no_grad()
@pytest.mark.parametrize('actor',[0,1])
@pytest.mark.parametrize('extensions',[(),(3,)])
def test_mixed_roots_equal_independent_legal_games(actor,extensions):
    torch.manual_seed(1121);h,k=3,6
    d=torch.rand(h,h,dtype=torch.float64);d=(d+d.T)/2
    t=torch.rand(h,h,k,dtype=d.dtype);t=((t+t.transpose(0,1))>1).to(d)
    x=torch.rand(3,h,dtype=d.dtype);x/=x.sum(1,keepdim=True)
    y=torch.rand_like(x);y/=y.sum(1,keepdim=True)
    net=ChoiceMatrixValue(d,t);net.correction.normal_(std=.8);net.prepare()
    lasts=[0,1,2];tree=GSGTree(k,0,actor,'cpu',2,extensions)
    e=MixedRootChoiceEngine(tree,d,t,3,net=net,actual_lasts=lasts,graph=False)
    e.configure(x,y);e.advance(256);p,r,v,br=e.inspect()
    assert not bool(p[actor][:,e.root_local].masked_select(~e.allowed[:,:,None]).any())
    for b,last in enumerate(lasts):
        tr=GSGTree(k,last,actor,'cpu',2,matching_extensions(tree,last))
        ref=ExplicitChoiceEngine(tr,d,t,net=net,graph=False);ref.configure(x[b:b+1],y[b:b+1]);ref.advance(256)
        pp,rr,vv,bb=ref.inspect()
        for s in (0,1):
            torch.testing.assert_close(v[s][b,0],vv[s][0,0],rtol=1e-8,atol=1e-10)
            torch.testing.assert_close(br[s][b,0],bb[s][0,0],rtol=1e-8,atol=1e-10)
        columns=tree.column[e.root_edges];old={int(c):i for i,c in enumerate(columns)}
        for j in range(int(tr.degrees[0])):
            col=int(tr.column[j]);a=p[actor][b,e.root_local[old[col]]];bval=pp[actor][0,tr.local[j]]
            torch.testing.assert_close(a,bval,rtol=1e-8,atol=1e-10)


@torch.no_grad()
def test_reused_root_buffers_equal_fresh_independent_solve():
    torch.manual_seed(1122);d=torch.ones(2,2,dtype=torch.float64)/4
    t=torch.randint(2,(2,2,5)).to(d);t=torch.maximum(t,t.transpose(0,1))
    net=ChoiceMatrixValue(d,t);net.correction.normal_(std=.4);net.prepare()
    tree=GSGTree(5,0,1,'cpu',2,(3,));x=d.new_tensor([[.2,.8],[.7,.3]])
    y=d.new_tensor([[.4,.6],[.5,.5]])
    reused=MixedRootChoiceEngine(tree,d,t,2,net=net,actual_lasts=[0,2],graph=False)
    reused.configure(x,y);reused.advance(32)
    addresses=(reused.allowed.data_ptr(),reused.root_payoff.data_ptr())
    reused.set_roots([3,1]);reused.configure(y,x);reused.advance(128)
    fresh=MixedRootChoiceEngine(tree,d,t,2,net=net,actual_lasts=[3,1],graph=False)
    fresh.configure(y,x);fresh.advance(128)
    assert addresses==(reused.allowed.data_ptr(),reused.root_payoff.data_ptr())
    for a,b in zip((*reused.p,*reused.inspect()[2]),(*fresh.p,*fresh.inspect()[2])):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
