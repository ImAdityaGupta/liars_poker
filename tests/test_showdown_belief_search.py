import torch
from scripts.showdown_belief_search import search, normalize, BeliefValue, SearchPolicy


def case():
    d=torch.tensor([[.1,.2],[.3,.4]])
    t=torch.tensor([[[1.,0.,0.],[0.,1.,0.]],[[1.,1.,0.],[0.,1.,1.]]])
    h=torch.tensor([[1.,0.,0.],[1.,0.,0.]])
    x=torch.tensor([[.3,.7],[.8,.2]]);y=torch.tensor([[.6,.4],[.2,.8]])
    def call(h,x,y,actor):
        last=torch.where(h.bool(),torch.arange(3),-1).amax(1)
        u=(2*t[:,:,last].permute(2,0,1)-1)*(1 if actor==1 else -1)
        v0=(u*d[None]*y[:,None]).sum(2)/(y@d.T).clamp_min(1e-30)
        v1=-(u*d[None]*x[:,:,None]).sum(1)/(x@d).clamp_min(1e-30)
        return v0,v1
    return d,t,h,x,y,call


def test_batch_and_conditional_zero_sum():
    d,t,h,x,y,f=case()
    for actor in (0,1):
        p,(v0,v1),q=search(d,t,h,x,y,actor,f,updates=80,details=True)
        for b in range(2):
            pp,vv=search(d,t,h[b:b+1],x[b:b+1],y[b:b+1],actor,f,updates=80)
            torch.testing.assert_close(p[b],pp[0])
            torch.testing.assert_close(v0[b],vv[0][0]);torch.testing.assert_close(v1[b],vv[1][0])
        torch.testing.assert_close((v0*x*(y@d.T)).sum(1)+(v1*y*(x@d)).sum(1),torch.zeros(2),atol=1e-6,rtol=0)
        assert (p[:,:,1]==0).all() and torch.allclose(p.sum(2),torch.ones_like(p[:,:,0]))


def test_terminal_game_finds_per_hand_best_action():
    d,t,h,x,y,f=case();h[:,1]=1
    for actor in (0,1):
        p,_=search(d,t,h,x,y,actor,f,updates=100)
        dd=d if actor==0 else d.T;tt=t if actor==0 else t.transpose(0,1)
        opp=y if actor==0 else x
        call=opp@(dd*-(2*tt[:,:,1]-1)).T
        raise_=opp@(dd*(2*tt[:,:,2]-1)).T
        obtained=p[:,:,0]*call+p[:,:,3]*raise_
        assert ((torch.maximum(call,raise_)-obtained)<.001).all()


def test_zero_support_finite_and_value_network_gradient():
    d,t,h,x,y,f=case();x[0]=0
    p,v=search(d,t,h,x,y,0,f,updates=4)
    assert torch.isfinite(p).all() and all(torch.isfinite(z).all() for z in v)
    net=BeliefValue(d,t,width=16)
    out=net(h,x,y,0);sum(z.square().mean() for z in out).backward()
    assert all(p.grad is not None for p in net.parameters())


def test_backups_match_independent_deal_enumeration():
    d,t,h,x,y,f=case()
    for actor in (0,1):
        p,(v0,v1),q=search(d,t,h,x,y,actor,f,updates=7,details=True)
        for root in range(2):
            payoff=torch.zeros_like(d)
            for i in range(2):
                for j in range(2):
                    own,opp=(i,j) if actor==0 else (j,i)
                    value=-p[root,own,0]*(2*t[i,j,0]-1)
                    for a in (1,2):
                        continuation=q[root,a,opp,0]*(2*t[i,j,a]-1)
                        for b in range(a+1,3):
                            continuation-=q[root,a,opp,b]*(2*t[i,j,b]-1)
                        value+=p[root,own,a+1]*continuation
                    payoff[i,j]=value*(1 if actor==0 else -1)
            expected0=(payoff*d*y[root][None]).sum(1)/(d@y[root])
            expected1=-(payoff*d*x[root][:,None]).sum(0)/(x[root]@d)
            torch.testing.assert_close(v0[root],expected0,atol=1e-6,rtol=1e-5)
            torch.testing.assert_close(v1[root],expected1,atol=1e-6,rtol=1e-5)


def test_repeated_policy_query_order_does_not_change_ranges():
    d,t,_,_,_,f=case();f.deal=d;f.truth=t
    class Game:
        k=3;device='cpu';hands=[torch.zeros(2,1),torch.zeros(2,1)]
        def probabilities(self,h,actor):
            last=torch.where(h.bool(),torch.arange(3),-1).max(1).values
            legal=torch.cat(((last>=0)[:,None],torch.arange(3)[None]>last[:,None]),1)
            return normalize(legal.float())[:,None].expand(-1,2,-1)
    batch=SearchPolicy(Game(),f,updates=7,batch=4)
    serial=SearchPolicy(Game(),f,updates=7,batch=1)
    histories=torch.tensor([[1.,1.,0.],[1.,0.,1.],[0.,1.,1.]])
    p=batch.probabilities(histories,0)
    other=torch.cat([serial.probabilities(h[None],0) for h in histories.flip(0)]).flip(0)
    torch.testing.assert_close(p,other)
    for key in batch.cache:
        for a,b in zip(batch.cache[key],serial.cache[key]):torch.testing.assert_close(a,b)


def test_asymmetric_multiple_raise_backups():
    torch.manual_seed(17)
    d=torch.rand(2,3);d[0,2]=0;d/=d.sum()
    t=(torch.rand(2,3,5)>.5).float()
    h=torch.zeros(3,5);h[:,0]=1;x=normalize(torch.rand(3,2));y=normalize(torch.rand(3,3))
    def oracle(h,x,y,actor):
        last=torch.where(h.bool(),torch.arange(5),-1).amax(1)
        u=(2*t[:,:,last].permute(2,0,1)-1)*(1 if actor==1 else -1)
        return ((u*d[None]*y[:,None]).sum(2)/(y@d.T).clamp_min(1e-30),
                -(u*d[None]*x[:,:,None]).sum(1)/(x@d).clamp_min(1e-30))
    for actor in (0,1):
        p,(v0,v1),q=search(d,t,h,x,y,actor,oracle,updates=9,details=True)
        for root in range(3):
            payoff=torch.zeros_like(d)
            for i in range(2):
                for j in range(3):
                    own,opp=(i,j) if actor==0 else (j,i)
                    z=-p[root,own,0]*(2*t[i,j,0]-1)
                    for a in range(1,5):
                        z+=p[root,own,a+1]*(q[root,a,opp,0]*(2*t[i,j,a]-1)-sum(
                            q[root,a,opp,b]*(2*t[i,j,b]-1) for b in range(a+1,5)))
                    payoff[i,j]=z*(1 if actor==0 else -1)
            torch.testing.assert_close(v0[root],(payoff*d*y[root][None]).sum(1)/(d@y[root]),atol=1e-6,rtol=1e-5)
            torch.testing.assert_close(v1[root],-(payoff*d*x[root][:,None]).sum(0)/(x[root]@d),atol=1e-6,rtol=1e-5)


def test_learned_boundary_and_search_preserve_zero_sum():
    d,t,h,x,y,f=case();net=BeliefValue(d,t,width=16,zero_sum=True)
    for actor in (0,1):
        v0,v1=net(h,x,y,actor)
        residual=(v0*x*(y@d.T)).sum(1)+(v1*y*(x@d)).sum(1)
        torch.testing.assert_close(residual,torch.zeros_like(residual),atol=1e-7,rtol=0)
        assert max(float(v0.abs().max()),float(v1.abs().max()))<=1
        _,(v0,v1)=search(d,t,h,x,y,actor,net,updates=5)
        residual=(v0*x*(y@d.T)).sum(1)+(v1*y*(x@d)).sum(1)
        torch.testing.assert_close(residual,torch.zeros_like(residual),atol=1e-7,rtol=0)
