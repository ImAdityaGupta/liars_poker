"""Research-only two-sided fixed-payoff continuation game.

The acting hand chooses CALL/continue. The other hand chooses one of two
latent continuation responses, without observing the acting hand. CALL has
the same exact payoff under both responses. These are abstract choices, not
additional poker plies. Linear average profiles define both value vectors.
"""
import torch
from torch import nn


class LeafSolve:
    def __init__(self, exact, matrices, own, other, deal, updates=64, graph=True):
        self.exact=exact.detach().clone();self.m=matrices.detach().clone()
        self.x=own.detach().clone();self.y=other.detach().clone();self.d=deal
        self.updates=updates;self.graph=None
        if graph and own.is_cuda:
            stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):self._run()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):self._run()
        else:self._run()

    @staticmethod
    def policy(reg):
        z=reg.sum(-1,keepdim=True)
        return torch.where(z>1e-30,reg/z.clamp_min(1e-30),.5)

    @torch.no_grad()
    def _run(self):
        x,y=self.x,self.y;m0,m1=self.m.unbind(1)
        mx=(y@self.d.T).clamp_min(1e-30);my=(x@self.d).clamp_min(1e-30)
        call=torch.bmm(self.exact,y[:,:,None]).squeeze(-1)/mx
        r=x.new_zeros(*x.shape,2);s=torch.zeros_like(r)
        pa=torch.full_like(r,.5);pb=torch.full_like(s,.5)
        aa=torch.zeros_like(pa);bb=torch.zeros_like(pb)
        for step in range(1,self.updates+1):
            cont=(torch.bmm(m0,(y*pb[:,:,0])[:,:,None])+torch.bmm(m1,(y*pb[:,:,1])[:,:,None])).squeeze(-1)/mx
            q=torch.stack((call,cont),-1);v=(q*pa).sum(-1,keepdim=True)
            r=(r+q-v).clamp_min(0);pa=self.policy(r)
            w=x*pa[:,:,1]
            # The CALL term is identical for both opponent actions and cancels.
            otherq=-torch.stack((torch.bmm(w[:,None],m0).squeeze(1),torch.bmm(w[:,None],m1).squeeze(1)),-1)/my[:,:,None]
            s=(s+otherq-(otherq*pb).sum(-1,keepdim=True)).clamp_min(0);pb=self.policy(s)
            aa=aa+step*pa;bb=bb+step*pb
        denom=self.updates*(self.updates+1)/2
        self.pa=aa/denom;self.pb=bb/denom

    @torch.no_grad()
    def solve(self,exact,matrices,own,other):
        self.exact.copy_(exact);self.m.copy_(matrices);self.x.copy_(own);self.y.copy_(other)
        if self.graph:self.graph.replay()
        else:self._run()
        return self.pa.clone(),self.pb.clone()


def profile_values(exact,matrices,x,y,d,pa,pb,actor,details=False):
    """Differentiable payoff regression at a fixed solved profile.

    Gradients do not differentiate equilibrium strategies. This is an explicit
    approximate fitting method, not an exact derivative of equilibrium CFVs.
    """
    m0,m1=matrices.unbind(1);mx=(y@d.T).clamp_min(1e-30);my=(x@d).clamp_min(1e-30)
    call=torch.bmm(exact,y[:,:,None]).squeeze(-1)/mx
    cont=(torch.bmm(m0,(y*pb[:,:,0])[:,:,None])+torch.bmm(m1,(y*pb[:,:,1])[:,:,None])).squeeze(-1)/mx
    va=pa[:,:,0]*call+pa[:,:,1]*cont
    common=torch.bmm((x*pa[:,:,0])[:,None],exact).squeeze(1)
    w=x*pa[:,:,1]
    mode=torch.stack((torch.bmm(w[:,None],m0).squeeze(1),torch.bmm(w[:,None],m1).squeeze(1)),-1)
    vo=-(common+(mode*pb).sum(-1))/my
    values=torch.cat((torch.where(actor[:,None]==0,va,vo),torch.where(actor[:,None]==0,vo,va)),1)
    if not details:return values
    joint=(x*mx).sum(1)
    gap=((torch.maximum(call,cont)*x*mx).sum(1)-(common+mode.min(-1).values).mul(y).sum(1))/joint
    return values,dict(gap=gap,call=call,continue_value=cont)


class BayesianLeaf(nn.Module):
    kind='bayesian_leaf'
    def __init__(self,d,t,base,updates=64,noise=.08,graph=True):
        super().__init__();self.h=len(d);self.updates=updates;self.graph=graph;self.solvers={}
        self.register_buffer('deal',d);self.register_buffer('call_utility',1-2*t.permute(2,0,1))
        perturb=noise*(1-base.abs())*torch.randn_like(base).tanh()
        self.experts=nn.Parameter(torch.stack((base+perturb,base-perturb),1).clamp(-1,1))

    def predict(self,last,x,y,actor,bounded=True,details=False):
        own=torch.where(actor[:,None]==0,x,y);other=torch.where(actor[:,None]==0,y,x)
        own=own/own.sum(1,keepdim=True).clamp_min(1e-30)
        other=other/other.sum(1,keepdim=True).clamp_min(1e-30)
        m=self.experts.clamp(-1,1)[last]*self.deal;exact=self.call_utility[last]*self.deal
        key=len(x)
        if key not in self.solvers:
            self.solvers[key]=LeafSolve(exact,m,own,other,self.deal,self.updates,self.graph)
        pa,pb=self.solvers[key].solve(exact,m,own,other)
        return profile_values(exact,m,own,other,self.deal,pa,pb,actor,details)

    def clear(self):self.solvers.clear()

    @torch.no_grad()
    def prepare(self):
        # Compatibility placeholder for parent tree construction only.
        self.call_payoff=self.experts.clamp(-1,1).mean(1)*self.deal
