"""Full-tree best responses and realization-weighted fictitious play.

Exact for the supplied (possibly estimated) leaf matrices. No hidden-hand
maximization, sampled traversals, fresh continuations, or production mutations.
"""
import time
import numpy as np
import torch
from scripts.showdown_four_meta_core import public_histories
from liars_poker.training.hybrid_prefix import PrefixLayout


class EarlyAverage:
    def __init__(self,g,options,owner):
        self.g,self.options,self.owner=g,options,owner
        self.hist=[torch.as_tensor(public_histories(g.k,d),device=g.device).long()
                   if d else torch.empty((1,0),device=g.device,dtype=torch.long) for d in range(5)]
        self.layouts=[PrefixLayout(g.policy.spec,d,g.device) for d in range(4)]
        self.tables=[torch.zeros(l.entries,device=g.device) for l in self.layouts]
        self.menu=torch.zeros((len(self.hist[4]),len(g.hands[owner]),options),device=g.device) if options>1 else None

    def indices(self,h):
        d=h.shape[1];l=self.layouts[d];g=self.g
        last=h[:,-1] if d else torch.full((len(h),),-1,device=g.device)
        width=g.k-last if d else torch.full_like(last,g.k)
        public=g.hid(h) if d else torch.zeros_like(last)
        cols=torch.arange(g.k+1,device=g.device)
        local=torch.where(cols[None]==0,0,cols[None]-last[:,None]-1) if d else (cols-1)[None].expand(len(h),-1)
        local=local.clamp_min(0).minimum(width[:,None]-1)
        idx=l.starts[public,None,None]+torch.arange(l.h,device=g.device)[None,:,None]*width[:,None,None]+local[:,None]
        return idx,g.legal[last+1]

    def probs(self,h):
        idx,legal=self.indices(h);v=self.tables[h.shape[1]][idx]*legal[:,None]
        total=v.sum(-1,keepdim=True)
        return torch.where(total>0,v/total.clamp_min(1e-30),legal[:,None]/legal.sum(-1)[:,None,None])

    def menu_probs(self,ids):
        if self.menu is None:return None
        v=self.menu[ids];s=v.sum(-1,keepdim=True)
        return torch.where(s>0,v/s.clamp_min(1e-30),torch.full_like(v,1/self.options))

    def reach(self,h,seat):
        r=torch.ones((len(h),len(self.g.hands[seat])),device=self.g.device,dtype=torch.float64)
        for d in range(seat,h.shape[1],2):
            p=self.probs(h[:,:d])
            r*=p.gather(2,(h[:,d]+1)[:,None,None].expand(-1,p.shape[1],1)).squeeze(2)
        return r

    def all_reaches(self,seat,batch):
        """Compute each parent distribution once, not once per descendant."""
        g=self.g;n=len(g.hands[seat])
        result=[torch.ones((1,n),device=g.device,dtype=torch.float64)]
        for d in range(4):
            child=torch.empty((len(self.hist[d+1]),n),device=g.device,dtype=torch.float64)
            if d%2!=seat:
                for lo in range(0,len(child),batch*8):
                    h=self.hist[d+1][lo:lo+batch*8]
                    ix=g.hid(h[:,:d]) if d else torch.zeros(len(h),device=g.device,dtype=torch.long)
                    child[lo:lo+len(h)]=result[d][ix]
            else:
                for lo in range(0,len(self.hist[d]),batch):
                    h=self.hist[d][lo:lo+batch]
                    last=h[:,-1] if d else torch.full((len(h),),-1,device=g.device)
                    row,claim=g.legal[last+1,1:].nonzero(as_tuple=True)
                    hchild=torch.cat((h[row],claim[:,None]),1)
                    p=self.probs(h)
                    child[g.hid(hchild)]=result[d][lo+row]*p[row,:,claim+1]
            result.append(child)
        return result

    @torch.inference_mode()
    def realize(self,batch=512):
        """Turn existing behavioral tables into one mixed-strategy seed."""
        fresh=[torch.zeros_like(t) for t in self.tables]
        for d in range(4):
            for lo in range(0,len(self.hist[d]),batch):
                h=self.hist[d][lo:lo+batch];idx,legal=self.indices(h)
                p=self.probs(h);r=self.reach(h,d%2)
                mask=legal[:,None].expand_as(idx)
                fresh[d][idx[mask]]=(p*r[:,:,None]).float()[mask]
        if self.menu is not None:
            for lo in range(0,len(self.hist[4]),batch):
                h=self.hist[4][lo:lo+batch]
                p=self.menu_probs(torch.arange(lo,lo+len(h),device=self.g.device))
                self.menu[lo:lo+len(h)]=self.reach(h,self.owner).float()[:,:,None]*p
        self.tables=fresh

    @torch.inference_mode()
    def accumulate(self,destination,seat,weight,batch=512):
        reaches=self.all_reaches(seat,batch)
        for d in range(seat,4,2):
            for lo in range(0,len(self.hist[d]),batch):
                h=self.hist[d][lo:lo+batch];idx,legal=self.indices(h)
                mask=legal[:,None].expand_as(idx)
                v=(self.probs(h)*reaches[d][lo:lo+len(h),:,None]*weight).float()
                destination.tables[d].index_add_(0,idx[mask],v[mask])
        if seat==self.owner and self.menu is not None:
            for lo in range(0,len(self.hist[4]),batch):
                hi=min(lo+batch,len(self.hist[4]));ids=torch.arange(lo,hi,device=self.g.device)
                destination.menu[lo:hi]+=(self.menu_probs(ids)*reaches[4][lo:hi,:,None]*weight).float()

    @torch.inference_mode()
    def add(self,seat,actions,menu_actions=None,weight=1.,batch=512):
        # Average complete pure strategies in realization space. Opponent reach
        # is intentionally absent; a rowwise unweighted average is incorrect.
        for d in range(seat,4,2):
            for lo in range(0,len(self.hist[d]),batch):
                h=self.hist[d][lo:lo+batch];n=len(h);own=torch.ones((n,len(self.g.hands[seat])),device=self.g.device)
                for prev in range(seat,d,2):
                    ids=self.g.hid(h[:,:prev]) if prev else torch.zeros(n,device=self.g.device,dtype=torch.long)
                    own*=actions[prev][ids]==h[:,prev,None]+1
                idx,_=self.indices(h);a=actions[d][lo:lo+n].long()
                chosen=idx.gather(2,a[:,:,None]).squeeze(2)
                self.tables[d].index_add_(0,chosen.flatten(),(own*weight).flatten())
        if seat==self.owner and self.menu is not None:
            for lo in range(0,len(self.hist[4]),batch):
                h=self.hist[4][lo:lo+batch];n=len(h);own=torch.ones((n,len(self.g.hands[seat])),device=self.g.device)
                for d in range(seat,4,2):
                    ids=self.g.hid(h[:,:d]) if d else torch.zeros(n,device=self.g.device,dtype=torch.long)
                    own*=actions[d][ids]==h[:,d,None]+1
                self.menu[lo:lo+n].scatter_add_(2,menu_actions[lo:lo+n,:,None].long(),(weight*own)[:,:,None])


@torch.inference_mode()
def best_response(avg,leaves,seat,batch=512,progress=None,cfr=False):
    """leaves(lo,hi,option) returns [history,pair], P1 +/-1 utility."""
    start=time.perf_counter();g=avg.g;opp=1-seat;n=len(g.hands[seat]);pair=g.pairs
    reaches=avg.all_reaches(opp,batch)
    def reduce(v):
        return torch.zeros((len(v),n),device=g.device,dtype=torch.float64).scatter_add_(1,pair[:,seat][None].expand(len(v),-1),v)
    values=torch.empty((len(avg.hist[4]),n),device=g.device,dtype=torch.float64)
    menu_actions=torch.empty((len(values),n),device=g.device,dtype=torch.int16) if not cfr and seat==avg.owner and avg.options>1 else None
    sign=1 if seat==0 else -1
    for lo in range(0,len(values),batch):
        h=avg.hist[4][lo:lo+batch];hi=lo+len(h)
        reach=reaches[4][lo:hi,pair[:,opp]]*g.weights[None]
        q=[];mp=avg.menu_probs(torch.arange(lo,hi,device=g.device)) if seat!=avg.owner and avg.options>1 else None
        v=torch.zeros((len(h),n),device=g.device,dtype=torch.float64)
        for m in range(avg.options):
            raw=leaves(lo,hi,m).double()*reach*sign
            if mp is not None:raw*=mp[:,pair[:,opp],m]
            reduced=reduce(raw)
            if seat==avg.owner:q.append(reduced)
            else:v+=reduced
        if seat==avg.owner:
            q=torch.stack(q,-1)
            if cfr and avg.options>1:
                p=avg.menu_probs(torch.arange(lo,hi,device=g.device));v=(p*q).sum(-1)
                avg.menu[lo:hi].add_((q-v[:,:,None]).float()).clamp_min_(0)
            else:
                v,a=q.max(-1)
                if menu_actions is not None:menu_actions[lo:hi]=a.to(torch.int16)
        values[lo:hi]=v
    if progress:progress('leaves',time.perf_counter()-start)
    actions={}
    truth=(g.truth[0].double()*2-1)[pair[:,0],pair[:,1]]
    for d in (3,2,1,0):
        result=torch.empty((len(avg.hist[d]),n),device=g.device,dtype=torch.float64)
        if d%2==seat and not cfr:actions[d]=torch.empty_like(result,dtype=torch.int16)
        for lo in range(0,len(result),batch):
            h=avg.hist[d][lo:lo+batch];hi=lo+len(h);count=len(h)
            reach=reaches[d][lo:hi,pair[:,opp]]*g.weights[None]
            last=h[:,-1] if d else torch.full((count,),-1,device=g.device)
            if d%2==seat:
                q=torch.full((count,n,g.k+1),-torch.inf,device=g.device,dtype=torch.float64)
                if d:q[:,:,0]=reduce(truth[:,last].T*reach*(1 if d%2 else -1)*sign)
                row,claim=g.legal[last+1,1:].nonzero(as_tuple=True)
                child=torch.cat((h[row],claim[:,None]),1)
                q[row,:,claim+1]=values[g.hid(child)]
                if cfr:
                    p=avg.probs(h);legal=g.legal[last+1][:,None].expand_as(q)
                    q=q.masked_fill(~legal,0);v=(q*p).sum(-1);result[lo:hi]=v
                    idx,_=avg.indices(h)
                    delta=(q-v[:,:,None]).float()
                    avg.tables[d][idx[legal]]=(avg.tables[d][idx[legal]]+delta[legal]).clamp_min(0)
                else:
                    result[lo:hi],a=q.max(-1);actions[d][lo:hi]=a.to(torch.int16)
            else:
                # Child values already contain this opponent action's reach.
                row,claim=g.legal[last+1,1:].nonzero(as_tuple=True)
                child=torch.cat((h[row],claim[:,None]),1)
                v=torch.zeros((count,n),device=g.device,dtype=torch.float64)
                v.index_add_(0,row,values[g.hid(child)])
                if d:
                    p=avg.probs(h)[:,:,0]
                    v+=reduce(truth[:,last].T*reach*p[:,pair[:,opp]]*(1 if d%2 else -1)*sign)
                result[lo:hi]=v
        values=result
    return dict(utility=float(values.sum()),actions=actions,menu_actions=menu_actions,seconds=time.perf_counter()-start)
