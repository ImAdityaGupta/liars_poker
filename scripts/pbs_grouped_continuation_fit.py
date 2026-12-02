"""Fit several independent per-claim games in one GPU graph.

No cross-claim parameter sharing. Each claim receives its own 64-PBS batch,
regret solve, loss, gradient norm cap, Adam moments, and held-out selection.
"""
import torch
from torch import nn


class GroupedFit(nn.Module):
    def __init__(self,d,truth,base,claims,kind,updates=64):
        super().__init__();self.kind=kind;self.h=len(d);self.g=len(claims);self.updates=updates
        self.register_buffer('deal',d)
        self.register_buffer('base',base[claims].detach().clone())
        self.register_buffer('call',(1-2*truth.permute(2,0,1)[claims])*d)
        self.a=self.b=2 if kind=='game' else 1
        m=self.base[:,None,None].expand(-1,self.a,self.b,-1,-1).clone()
        if kind=='game':
            noise=.08*(1-self.base.abs())[:,None,None]*torch.randn_like(m).tanh()
            m+=noise-noise.mean((1,2),keepdim=True)
        self.experts=nn.Parameter(m.clamp(-1,1))

    @staticmethod
    def probability(r):
        z=r.sum(-1,keepdim=True)
        return torch.where(z>1e-30,r/z.clamp_min(1e-30),1/r.shape[-1])

    def predict(self,x,y,updates=None,details=False):
        # x,y: claim-group, PBS, private hand. All actor-canonicalized.
        g,n,h=x.shape;a,b=self.a,self.b
        m=(self.experts.clamp(-1,1)*self.deal).permute(0,3,1,4,2).reshape(g,h*a,h*b)
        mx=(y@self.deal.T).clamp_min(1e-30);my=(x@self.deal).clamp_min(1e-30)
        qc=torch.bmm(y,self.call.transpose(1,2))/mx
        if self.kind=='dense':
            qa=torch.bmm(y,m.transpose(1,2))/mx
            with torch.no_grad():choose=(qa>=qc).to(x.dtype)
            pa=torch.stack((1-choose,choose),-1);pb=torch.ones_like(y[:,:,:,None])
        else:
            with torch.no_grad():
                mm=m.detach();ra=x.new_zeros(g,n,h,a+1);rb=y.new_zeros(g,n,h,b)
                pa=torch.full_like(ra,1/(a+1));pb=torch.full_like(rb,1/b)
                sa=torch.zeros_like(pa);sb=torch.zeros_like(pb)
                for step in range(1,(updates or self.updates)+1):
                    q=torch.bmm((y[:,:,:,None]*pb).flatten(2),mm.transpose(1,2)).reshape(g,n,h,a)/mx[:,:,:,None]
                    q=torch.cat((qc[:,:,:,None],q),-1)
                    ra=(ra+q-(q*pa).sum(-1,keepdim=True)).clamp_min(0);pa=self.probability(ra)
                    otherq=-torch.bmm((x[:,:,:,None]*pa[:,:,:,1:]).flatten(2),mm).reshape(g,n,h,b)/my[:,:,:,None]
                    rb=(rb+otherq-(otherq*pb).sum(-1,keepdim=True)).clamp_min(0);pb=self.probability(rb)
                    sa=sa+step*pa;sb=sb+step*pb
                denom=(updates or self.updates)*((updates or self.updates)+1)/2
                pa=sa/denom;pb=sb/denom
        qa=torch.bmm((y[:,:,:,None]*pb).flatten(2),m.transpose(1,2)).reshape(g,n,h,a)/mx[:,:,:,None]
        va=pa[:,:,:,0]*qc+(pa[:,:,:,1:]*qa).sum(-1)
        common=torch.bmm(x*pa[:,:,:,0],self.call)
        qb=torch.bmm((x[:,:,:,None]*pa[:,:,:,1:]).flatten(2),m).reshape(g,n,h,b)
        vo=-(common+(qb*pb).sum(-1))/my
        out=torch.cat((va,vo),-1)
        if not details:return out
        gap=((torch.cat((qc[:,:,:,None],qa),-1).max(-1).values*x*mx).sum(-1)-((common+qb.min(-1).values)*y).sum(-1))/(x*mx).sum(-1)
        return out,dict(gap=gap)


class FitGraph:
    def __init__(self,model,data,batch=64,lr=.0003,graph=True):
        self.model=model;self.data=data;self.batch=batch
        self.opt=torch.optim.Adam(model.parameters(),lr=lr,capturable=graph,foreach=False)
        self.groups=torch.arange(model.g,device=model.deal.device)[:,None]
        self.generator=None
        self.graph=None
        if graph:
            original=model.experts.detach().clone()
            stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):self.step()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=stream):self.step()
            with torch.no_grad():
                model.experts.copy_(original)
                for state in self.opt.state.values():
                    for value in state.values():
                        if isinstance(value,torch.Tensor):value.zero_()
            del original

    def step(self):
        ix=torch.randint(self.data['x'].shape[1],(self.model.g,self.batch),device=self.model.deal.device)
        x,y,target,weights=[self.data[k][self.groups,ix] for k in ('x','y','target','weights')]
        self.opt.zero_grad(set_to_none=True)
        pred=self.model.predict(x,y)
        self.loss=((pred-target).square()*weights).sum(-1).mean(1)+.001*(self.model.experts-self.model.base[:,None,None]).square().mean((1,2,3,4))
        self.loss.sum().backward()
        grad=self.model.experts.grad
        norm=grad.square().sum((1,2,3,4),keepdim=True).sqrt()
        grad.mul_((5/norm.clamp_min(1e-12)).clamp_max(1))
        self.opt.step()
        with torch.no_grad():self.model.experts.clamp_(-1,1)

    def advance(self,steps):
        for _ in range(steps):
            if self.graph:self.graph.replay()
            else:self.step()

    def close(self):self.graph=None
