import pytest
import torch
from tests.test_pbs_sog import toy
from scripts.pbs_gsg_search import GSGTree
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
from scripts.pbs_sog_explicit_choice import ExplicitChoiceEngine
from scripts.pbs_sog_bayesian_choice import BayesianMatrixValue,BayesianChoiceEngine,flat_actions,solve_flat


@torch.no_grad()
@pytest.mark.parametrize('actor',[0,1])
def test_duplicate_opponent_choices_reduce_to_one_sided_game(actor):
    torch.manual_seed(2323);d,t,x,y=toy()
    one=ChoiceMatrixValue(d,t);one.correction.normal_(std=.6);one.prepare()
    two=BayesianMatrixValue(d,t);two.correction.copy_(one.correction[:,None]);two.prepare()
    tr=GSGTree(3,-1,actor,'cpu',2);results=[]
    for cls,net in ((ExplicitChoiceEngine,one),(BayesianChoiceEngine,two)):
        e=cls(tr,d,t,net=net,graph=False);e.configure(x,y);e.advance(128)
        p,r,v,br=e.inspect();results.append([z.clone() for z in (*p,*v,*br)])
    for a,b in zip(*results):torch.testing.assert_close(a,b,rtol=1e-8,atol=1e-10)


@torch.no_grad()
def test_flat_values_zero_sum_and_convergence():
    torch.manual_seed(343);b,h=3,3
    call=torch.randn(b,h,h,dtype=torch.float64);u=torch.randn(b,2,h,h,dtype=torch.float64)
    x=torch.rand(b,h,dtype=torch.float64);x/=x.sum(1,keepdim=True)
    y=torch.rand_like(x);y/=y.sum(1,keepdim=True)
    p=solve_flat(call,u,x,y,2048)
    q=[flat_actions(call,u,x,y,*p,s) for s in (0,1)];v=[(a*z).sum(1) for a,z in zip(q,p)]
    torch.testing.assert_close((v[0]*x).sum(1),-(v[1]*y).sum(1))
    gap=(q[0].max(1).values*x).sum(1)+(q[1].max(1).values*y).sum(1)
    assert float(gap.max())<.002
    # Compare the batched expression against independent scalar enumeration.
    for k in range(b):
        value=0.
        for i in range(h):
            for j in range(h):
                payoff=p[0][k,0,i]*call[k,i,j]+p[0][k,1,i]*sum(p[1][k,a,j]*u[k,a,i,j] for a in (0,1))
                value+=x[k,i]*y[k,j]*payoff
        torch.testing.assert_close(value,(v[0][k]*x[k]).sum())


def test_fitting_unroll_gradient_matches_finite_differences():
    torch.manual_seed(98)
    call=torch.randn(1,2,2,dtype=torch.float64)
    u=torch.randn(1,2,2,2,dtype=torch.float64,requires_grad=True)
    x=torch.tensor([[.4,.6]],dtype=torch.float64);y=torch.tensor([[.7,.3]],dtype=torch.float64)
    def f(payoff):
        p=solve_flat(call,payoff,x,y,8)
        return torch.cat([(flat_actions(call,payoff,x,y,*p,s)*p[s]).sum(1) for s in (0,1)],1)
    assert torch.autograd.gradcheck(f,(u,),eps=1e-6,atol=1e-5,rtol=1e-4)


def test_model_prediction_has_fixed_seat_heads_and_valid_gradients():
    d,t,x,y=toy();net=BayesianMatrixValue(d,t,fit_updates=8)
    with torch.no_grad():net.correction.normal_(std=.4)
    xx=x.repeat(2,1);yy=y.repeat(2,1);last=torch.tensor([0,1]);actor=torch.tensor([0,1])
    v=net.predict(last,xx,yy,actor);assert v.shape==(2,2*len(d))
    weights=torch.cat((xx*(yy@d.T),yy*(xx@d)),1)
    torch.testing.assert_close((v*weights).sum(1),torch.zeros(2,dtype=d.dtype),rtol=0,atol=1e-12)
    v.square().mean().backward();assert torch.isfinite(net.correction.grad).all()
