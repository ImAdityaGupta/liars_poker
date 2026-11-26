"""Small Bayesian game over frozen legal shallow continuation strategies.

Each player selects a library strategy conditional only on its own hand.
The resulting pair then plays the two-action/forced-CALL game. Cross-play
payoffs are compiled exactly; this is not a joint-hand action oracle.
"""
import torch


def cross_profile_payoff(engine, include_call=False):
    """Actor-oriented matrix [(own hand, own menu), (other hand, other menu)]."""
    assert engine.mode=='call'
    p0,p1=engine.averages[0]
    if include_call:
        c0=torch.zeros_like(p0[:1]);c0[:,0]=1
        c1=torch.zeros_like(p1[:1]);c1[:,:,0]=1
        p0=torch.cat((p0,c0));p1=torch.cat((p1,c1))
    menus=len(p0)
    cross=p0[:,0].T[:,:,None,None]*engine.call[:,None,:,None]
    cross=cross.expand(-1,-1,-1,menus).clone()
    if engine.n:
        raises=p1.clone();raises[:,:,0]=0
        reply=p1[:,:,0,None,:]*engine.u-torch.einsum('rabj,bij->raij',raises,engine.u)
        cross+=torch.einsum('aix,bixy->xayb',p0[:,1:],reply)
    return cross.reshape(engine.h*menus,engine.h*menus).contiguous()


class ShallowMenuEngine:
    def __init__(self,d,payoff,menus,batch,actor=0,graph=True):
        self.d=d if actor==0 else d.T;self.payoff=payoff;self.menus=menus;self.actor=actor
        h=len(d);self.h=h
        self.x=d.new_ones((batch,h));self.y=self.x.clone()
        self.p=d.new_full((batch,h,menus),1/menus);self.q=self.p.clone()
        self.rp=torch.zeros_like(self.p);self.rq=torch.zeros_like(self.p)
        self.sp=torch.zeros_like(self.p);self.sq=torch.zeros_like(self.p)
        self.t=d.new_zeros(());self.graph=None
        if graph and d.is_cuda:
            stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):self.step()
            torch.cuda.current_stream().wait_stream(stream);self.reset()
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):self.step()
            self.reset()

    def reset(self):
        self.p.fill_(1/self.menus);self.q.fill_(1/self.menus)
        for z in (self.rp,self.rq,self.sp,self.sq,self.t):z.zero_()

    def match(self,r):
        mass=r.sum(2,keepdim=True)
        return torch.where(mass>0,r/torch.where(mass>0,mass,1),1/self.menus)

    def action_values(self,p,q):
        a=((self.y[:,:,None]*q).flatten(1)@self.payoff.T).reshape_as(p)
        b=-((self.x[:,:,None]*p).flatten(1)@self.payoff).reshape_as(q)
        return a,b

    def step(self):
        weight=self.t+1;self.sp.add_(weight*self.p);self.sq.add_(weight*self.q)
        a=((self.y[:,:,None]*self.q).flatten(1)@self.payoff.T).reshape_as(self.p)
        self.rp.add_(a-(a*self.p).sum(2,keepdim=True)).clamp_min_(0)
        self.p.copy_(self.match(self.rp))
        b=-((self.x[:,:,None]*self.p).flatten(1)@self.payoff).reshape_as(self.q)
        self.rq.add_(b-(b*self.q).sum(2,keepdim=True)).clamp_min_(0)
        self.q.copy_(self.match(self.rq));self.t.add_(1)

    @torch.no_grad()
    def run(self,x,y,updates):
        n=len(x);xx,yy=(x,y) if self.actor==0 else (y,x)
        self.x[:n].copy_(xx);self.y[:n].copy_(yy)
        self.x[n:].copy_(xx[-1:]);self.y[n:].copy_(yy[-1:]);self.reset()
        for _ in range(updates):
            if self.graph is None:self.step()
            else:self.graph.replay()
        weight=self.t*(self.t+1)/2
        p=self.sp/weight;q=self.sq/weight
        a,b=self.action_values(p,q)
        mass=(self.y@self.d.T,self.x@self.d)
        values=((p*a).sum(2)/mass[0].clamp_min(1e-30),(q*b).sum(2)/mass[1].clamp_min(1e-30))
        joint=(self.x*mass[0]).sum(1)
        gap=((a.max(2).values*self.x).sum(1)+(b.max(2).values*self.y).sum(1))/joint
        if self.actor:values=values[::-1]
        return dict(values=tuple(v[:n] for v in values),gap=gap[:n],policies=(p[:n],q[:n]))
