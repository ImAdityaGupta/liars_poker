"""Experimental two-public-action search with belief-conditioned leaf values.

Values are conditional signed utilities for EVERY private hand, including
counterfactual hands. Reach vectors are per-seat likelihood factors, not
independent posterior marginals. The deal kernel retains card removal.
This pilot uses average-strategy belief handoff: it is NOT safe ReBeL search.
"""
import torch
from torch import nn


def normalize(x):
    return x / x.sum(-1, keepdim=True).clamp_min(1e-30)


class BeliefValue(nn.Module):
    def __init__(self, deal, truth, width=256, zero_sum=False):
        super().__init__()
        self.register_buffer('deal', deal.float())
        self.register_buffer('truth', truth.float())  # [hand0,hand1,claim]
        self.n0, self.n1, self.k = truth.shape
        self.zero_sum=zero_sum
        size = self.k + 2*(self.n0+self.n1) + 1
        self.net = nn.Sequential(nn.Linear(size,width),nn.ReLU(),
                                 nn.Linear(width,width),nn.ReLU(),
                                 nn.Linear(width,self.n0+self.n1),nn.Tanh())

    def features(self, history, r0, r1, actor):
        r0,r1=normalize(r0),normalize(r1)
        last=torch.where(history.bool(),torch.arange(self.k,device=history.device),-1).amax(1)
        signed=2*self.truth[:,:,last.clamp_min(0)].permute(2,0,1)-1
        mass0=r1@self.deal.T;mass1=r0@self.deal
        t0=(signed*self.deal[None]*r1[:,None]).sum(2)/mass0.clamp_min(1e-30)
        t1=(signed*self.deal[None]*r0[:,:,None]).sum(1)/mass1.clamp_min(1e-30)
        t0=t0*(last>=0)[:,None];t1=t1*(last>=0)[:,None]
        turn=torch.full((len(history),1),float(actor),device=history.device)
        return torch.cat((history,r0,r1,t0,t1,turn),1)

    def forward(self, history, r0, r1, actor):
        # Multiple minibatches avoid large transient feature tensors.
        output=[]
        for h,x,y in zip(history.split(4096),r0.split(4096),r1.split(4096)):
            output.append(self.net(self.features(h,x,y,actor)))
        value=torch.cat(output)
        v0,v1=value[:,:self.n0],value[:,self.n0:]
        if self.zero_sum:
            x,y=normalize(r0),normalize(r1)
            m0=x*(y@self.deal.T);m1=y*(x@self.deal)
            shift=((m0*v0).sum(1)+(m1*v1).sum(1))/(2*m0.sum(1).clamp_min(1e-30))
            v0=v0-shift[:,None];v1=v1-shift[:,None]
            # Common scaling preserves zero sum and the legal utility bounds.
            scale=torch.maximum(v0.abs().amax(1),v1.abs().amax(1)).clamp_min(1)
            v0=v0/scale[:,None];v1=v1/scale[:,None]
        # Highest claim permits only CALL: never approximate this boundary.
        forced=history[:,-1]>0
        if bool(forced.any()):
            u=(2*self.truth[:,:,-1]-1)*(1 if actor==1 else -1)
            z0=(r1@(self.deal*u).T)/(r1@self.deal.T).clamp_min(1e-30)
            z1=-(r0@(self.deal*u))/(r0@self.deal).clamp_min(1e-30)
            v0=torch.where(forced[:,None],z0,v0);v1=torch.where(forced[:,None],z1,v1)
        return v0,v1


@torch.no_grad()
def search(deal, truth, history, r0, r1, actor, value_fn, *, updates=16,
           initial=None, initial_reply=None, details=False):
    """Batch roots with the SAME latest claim and player to act.

    Enumerate all legal raises and replies; never enumerate private deals in
    the value network. Both players' regrets receive exact local-tree backups
    against the supplied approximate leaf oracle. Simultaneous CFR+ updates.
    """
    device=history.device; k=truth.shape[-1]; batch=len(history)
    lasts=torch.where(history.bool(),torch.arange(k,device=device),-1).amax(1)
    if not bool((lasts==lasts[0]).all()):raise ValueError('Group roots by latest claim')
    last=int(lasts[0]);claims=torch.arange(last+1,k,device=device)
    a=len(claims)+1; na=deal.shape[actor]; nb=deal.shape[1-actor]
    d=deal if actor==0 else deal.T
    t=truth if actor==0 else truth.transpose(0,1)
    ra,rb=(r0,r1) if actor==0 else (r1,r0)
    root_legal=torch.ones(a,device=device,dtype=torch.bool);root_legal[0]=last>=0
    reply_legal=torch.zeros((a,a),device=device,dtype=torch.bool)
    reply_legal[:,0]=True
    reply_legal|=torch.arange(a,device=device)[None]>torch.arange(a,device=device)[:,None]
    reply_legal[0,1:]=False
    cols=torch.cat((claims.new_zeros(1),claims+1))
    p=normalize(root_legal.float().expand(batch,na,a).clone()) if initial is None else normalize(initial[:,:,cols].clone())
    q=normalize(reply_legal.float()[None,:,None].expand(batch,a,nb,a).clone())
    if initial_reply is not None and a>1:
        q[:,1:]=normalize(initial_reply[:,:,:,cols].masked_fill(~reply_legal[None,1:,None],0))
    ma=rb@d.T;mb=ra@d
    rp=.01*p*ma[:,:,None];rq=.01*q*mb[:,None,:,None]
    sp=torch.zeros_like(p);sq=torch.zeros_like(q)
    ai,bi=torch.triu_indices(a,a,offset=1,device=device);keep=ai>0;ai,bi=ai[keep],bi[keep]
    lh=history[:,None].expand(-1,len(ai),-1).clone()
    if len(ai):
        lh.scatter_(2,claims[ai-1][None,:,None].expand(batch,-1,-1),1)
        lh.scatter_(2,claims[bi-1][None,:,None].expand(batch,-1,-1),1)
    sign=2*t-1
    root_sign=sign[:,:,max(0,last)]
    raise_sign=sign[:,:,claims].permute(2,0,1)

    def backup(p,q):
        av=torch.zeros_like(p);bv=torch.zeros_like(q)
        if last>=0:av[:,:,0]=torch.einsum('xy,xy,by->bx',d,-root_sign,rb)
        if a>1:
            av[:,:,1:]=torch.einsum('xy,axy,bay->bxa',d,raise_sign,rb[:,None]*q[:,1:,:,0])
            bv[:,1:,:,0]=-torch.einsum('xy,axy,bax->bay',d,raise_sign,ra[:,None]*p[:,:,1:].transpose(1,2))
        if len(ai):
            la=ra[:,None]*p[:,:,ai].transpose(1,2)
            lb=rb[:,None]*q.permute(0,1,3,2)[:,ai,bi]
            lr0,lr1=(la,lb) if actor==0 else (lb,la)
            v0,v1=value_fn(lh.reshape(-1,k),lr0.reshape(-1,deal.shape[0]),lr1.reshape(-1,deal.shape[1]),actor)
            va,vb=(v0,v1) if actor==0 else (v1,v0)
            va=va.reshape(batch,len(ai),na)*(lb@d.T)
            vb=vb.reshape(batch,len(ai),nb)*(la@d)
            av.scatter_add_(2,ai[None,None].expand(batch,na,-1),va.transpose(1,2))
            bv.permute(0,1,3,2)[:,ai,bi]=vb
        root_a=(p*av).sum(2)
        root_b=(q*bv).sum((1,3))
        if last>=0:root_b+=torch.einsum('xy,xy,bx->by',d,root_sign,ra*p[:,:,0])
        return av,bv,root_a,root_b

    for iteration in range(1,updates+1):
        av,bv,va,vb=backup(p,q)
        rp=(rp+av-va[:,:,None]).clamp_min(0).masked_fill(~root_legal,0)
        rq=(rq+bv-(q*bv).sum(3,keepdim=True)).clamp_min(0).masked_fill(~reply_legal[None,:,None],0)
        sp+=iteration*p;sq+=iteration*q
        p=torch.where(rp.sum(2,keepdim=True)>0,normalize(rp),normalize(root_legal.float()).expand_as(p))
        q=torch.where(rq.sum(3,keepdim=True)>0,normalize(rq),normalize(reply_legal.float())[None,:,None].expand_as(q))
    p=normalize(sp);q=normalize(sq)
    _,_,va,vb=backup(p,q)
    va=va/ma.clamp_min(1e-30);vb=vb/mb.clamp_min(1e-30)
    out=torch.zeros((batch,na,k+1),device=device);out[:,:,cols]=p
    v0,v1=(va,vb) if actor==0 else (vb,va)
    if details:return out,(v0,v1),q
    return out,(v0,v1)


class SearchPolicy:
    """Deterministic history-defined policy with reconstructible belief handoff.

    At every prefix both seats are assumed to use THIS search policy. This is
    unsafe average-policy resolving, explicitly not the sampled-iterate ReBeL
    construction. Cache contains whole public-state hand rows, never deals.
    """
    def __init__(self, game, model, updates=16, batch=8):
        self.g,self.model,self.updates,self.batch=game,model,updates,batch
        self.cache={};self.solved=0
        self.deal=model.deal;self.truth=model.truth

    @torch.no_grad()
    def probabilities(self,histories,actor):
        g=self.g
        keys=[tuple(row.nonzero()[0].tolist()) for row in histories.cpu().numpy()]
        missing=set(keys)-self.cache.keys()
        prefixes=set()
        for key in missing:
            for depth in range(len(key)+1):
                if key[:depth] not in self.cache:prefixes.add(key[:depth])
        groups={}
        for key in prefixes:groups.setdefault((len(key),key[-1] if key else -1),[]).append(key)
        for (depth,last),group in sorted(groups.items()):
            for start in range(0,len(group),self.batch):
                batch=group[start:start+self.batch];h=torch.zeros((len(batch),g.k),device=g.device)
                x=[];y=[]
                for i,key in enumerate(batch):
                    if key:
                        parent,r0,r1=self.cache[key[:-1]]
                        r0,r1=r0.clone(),r1.clone()
                        if (depth-1)%2==0:r0*=parent[:,key[-1]+1]
                        else:r1*=parent[:,key[-1]+1]
                        h[i,list(key)]=1
                    else:r0=torch.ones(len(g.hands[0]));r1=torch.ones(len(g.hands[1]))
                    x.append(r0);y.append(r1)
                x=normalize(torch.stack(x).to(g.device));y=normalize(torch.stack(y).to(g.device))
                initial=g.probabilities(h,depth%2).float()
                p,_=search(self.deal,self.truth,h,x,y,depth%2,self.model,updates=self.updates,initial=initial)
                for key,pi,rx,ry in zip(batch,p.cpu(),x.cpu(),y.cpu()):self.cache[key]=(pi,rx,ry)
                self.solved+=len(batch)
        if any(len(key)%2!=actor for key in keys):raise ValueError('Wrong actor')
        return torch.stack([self.cache[key][0] for key in keys]).to(g.device)


def load_search_policy(checkpoint, device='cuda', batch=8):
    """Reconstruct a frozen playable pilot; preserve its baseline artifact too."""
    from scripts.showdown_four_meta_core import Game,load
    state=torch.load(checkpoint,map_location=device,weights_only=True)
    g=Game(load(state['baseline'],device=device))
    model=BeliefValue(state['model']['deal'],state['model']['truth'],zero_sum=state.get('zero_sum',False)).to(device)
    model.load_state_dict(state['model']);model.eval()
    return g,model,SearchPolicy(g,model,updates=state['search_updates'],batch=batch)
