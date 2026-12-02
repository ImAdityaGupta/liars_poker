"""Single-claim research model: CALL plus A continuations versus B responses.

Both players choose by their hypothetical private hand. Payoffs remain fixed;
the equilibrium responds to both public ranges. Training differentiates payoff
values at the solved average profile, not through equilibrium strategies.
"""
import torch
from torch import nn


class GameSolve:
    def __init__(self,call,m,own,other,d,a,b,updates=64,graph=True):
        self.call=call.detach().clone();self.m=m.detach().clone()
        self.x=own.detach().clone();self.y=other.detach().clone();self.d=d
        self.a=a;self.b=b;self.updates=updates;self.graph=None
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
        mass=reg.sum(-1,keepdim=True)
        return torch.where(mass>1e-30,reg/mass.clamp_min(1e-30),1/reg.shape[-1])

    @torch.no_grad()
    def _run(self):
        x,y=self.x,self.y;n,h=x.shape;a,b=self.a,self.b
        mx=(y@self.d.T).clamp_min(1e-30);my=(x@self.d).clamp_min(1e-30)
        qc=(y@self.call.T)/mx
        ra=x.new_zeros(n,h,a+1);rb=y.new_zeros(n,h,b)
        pa=torch.full_like(ra,1/(a+1));pb=torch.full_like(rb,1/b)
        sa=torch.zeros_like(pa);sb=torch.zeros_like(pb)
        for step in range(1,self.updates+1):
            weighted=(y[:,:,None]*pb).flatten(1)
            q=(weighted@self.m.T).reshape(n,h,a)/mx[:,:,None]
            q=torch.cat((qc[:,:,None],q),-1)
            ra=(ra+q-(q*pa).sum(-1,keepdim=True)).clamp_min(0);pa=self.policy(ra)
            otherq=-((x[:,:,None]*pa[:,:,1:]).flatten(1)@self.m).reshape(n,h,b)/my[:,:,None]
            rb=(rb+otherq-(otherq*pb).sum(-1,keepdim=True)).clamp_min(0);pb=self.policy(rb)
            sa=sa+step*pa;sb=sb+step*pb
        denom=self.updates*(self.updates+1)/2
        self.pa=sa/denom;self.pb=sb/denom

    @torch.no_grad()
    def solve(self,call,m,own,other):
        self.call.copy_(call);self.m.copy_(m);self.x.copy_(own);self.y.copy_(other)
        if self.graph:self.graph.replay()
        else:self._run()
        return self.pa.clone(),self.pb.clone()


class SmallContinuationGame(nn.Module):
    def __init__(self,d,t,base,claim,a=2,b=2,updates=64,graph=True):
        super().__init__();self.claim=claim;self.a=a;self.b=b;self.h=len(d)
        self.updates=updates;self.graph=graph;self.solvers={}
        self.register_buffer('deal',d);self.register_buffer('call_utility',1-2*t.permute(2,0,1))
        noise=.08*(1-base.abs())[None,None]*torch.randn(a,b,*base.shape,device=d.device).tanh()
        noise-=noise.mean((0,1),keepdim=True)
        self.experts=nn.Parameter((base[None,None]+noise).clamp(-1,1))

    def predict(self,last,x,y,actor,bounded=True,details=False):
        own=torch.where(actor[:,None]==0,x,y);other=torch.where(actor[:,None]==0,y,x)
        own=own/own.sum(1,keepdim=True).clamp_min(1e-30);other=other/other.sum(1,keepdim=True).clamp_min(1e-30)
        # One shared payoff matrix per local model, not one matrix per batch
        # element: pack hand/action axes and use GEMM across all PBSs.
        m=(self.experts.clamp(-1,1)*self.deal).permute(2,0,3,1).reshape(self.h*self.a,self.h*self.b)
        call=self.call_utility[self.claim]*self.deal
        if len(x) not in self.solvers:self.solvers[len(x)]=GameSolve(call,m,own,other,self.deal,self.a,self.b,self.updates,self.graph)
        pa,pb=self.solvers[len(x)].solve(call,m,own,other)
        mx=(other@self.deal.T).clamp_min(1e-30);my=(own@self.deal).clamp_min(1e-30)
        qc=(other@call.T)/mx
        qa=((other[:,:,None]*pb).flatten(1)@m.T).reshape(len(x),self.h,self.a)/mx[:,:,None]
        va=pa[:,:,0]*qc+(pa[:,:,1:]*qa).sum(-1)
        common=(own*pa[:,:,0])@call
        qb=((own[:,:,None]*pa[:,:,1:]).flatten(1)@m).reshape(len(x),self.h,self.b)
        vo=-(common+(qb*pb).sum(-1))/my
        out=torch.cat((torch.where(actor[:,None]==0,va,vo),torch.where(actor[:,None]==0,vo,va)),1)
        if not details:return out
        gap=((torch.cat((qc[:,:,None],qa),-1).max(-1).values*own*mx).sum(1)-((common+qb.min(-1).values)*other).sum(1))/(own*mx).sum(1)
        return out,dict(gap=gap,pa=pa,pb=pb)

    def clear(self):self.solvers.clear()
