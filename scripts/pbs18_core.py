"""Batched small public-belief games with exact terminal and best-response backups.

Ranges are likelihood factors, not independent posterior marginals. Signed
utilities are +/-1. gap_percent is half the signed NashConv times 100, matching
1 - (defender P1 win + defender P2 win). No sampled outcomes enter these checks.
"""
from math import comb
from itertools import combinations
import numpy as np
import torch
from torch import nn
from liars_poker.core import GameSpec, possible_starting_hands
from liars_poker.env import rules_for_spec


def normalize(x):
    total=x.sum(-1,keepdim=True)
    scale=torch.where((total>0)&(total<1e-20),1e20,1.)
    return (x*scale)/torch.where(total>0,total*scale,torch.ones_like(total))


def game18(device='cpu'):
    spec = GameSpec(4, 4, 2, ('RankHigh', 'Pair', 'TwoPair', 'Trips'), True)
    rules = rules_for_spec(spec)
    hands = list(possible_starting_hands(spec))
    counts = np.array([[h.count(r) for r in range(5)] for h in hands])
    d = np.zeros((len(hands), len(hands)))
    for i, c in enumerate(counts):
        for j, b in enumerate(counts):
            if np.any(c+b > 4): continue
            d[i,j] = np.prod([comb(4, int(n)) for n in c[1:]])/comb(16,2)
            d[i,j] *= np.prod([comb(4-int(n), int(m)) for n,m in zip(c[1:],b[1:])])/comb(14,2)
    t = np.array([[[rules.claim_holds(k, x+y) for k in range(len(rules.claims))]
                   for y in counts] for x in counts])
    assert len(rules.claims) == 18 and len(hands) == 10 and abs(d.sum()-1)<1e-12
    return (torch.tensor(d, dtype=torch.float32, device=device),
            torch.tensor(t, dtype=torch.float32, device=device),
            torch.tensor(counts[:,1:], dtype=torch.float32, device=device))


class Tree:
    """Packed edges, grouped by depth; one entry per public node and private hand."""
    def __init__(self, deal, truth, last, actor, depth=None, shared_calls=False):
        self.d, self.t, self.last, self.actor = deal, truth, last, actor
        self.device = deal.device; self.h = deal.shape[0]; self.k = truth.shape[-1]
        self.remaining = self.k-last-1
        self.depth = self.remaining if depth is None else min(depth, self.remaining)
        # Include forced-call nodes at maximum depth when there are no raises left.
        masks = ([m for m in range(1 << self.remaining)] if self.depth==self.remaining else
                 [sum(1<<i for i in group) for n in range(self.depth+1) for group in combinations(range(self.remaining),n)])
        masks.sort(key=lambda m: (m.bit_count(),m))
        index = {m:i for i,m in enumerate(masks)}
        self.masks = masks; self.n = len(masks)
        lasts = [last if m==0 else last+m.bit_length() for m in masks]
        acts = [(actor+m.bit_count())%2 for m in masks]
        parent=[]; child=[]; column=[]; self.levels=[]; self.boundary=[]
        def idx(a): return torch.tensor(a, device=self.device, dtype=torch.long)
        for level in range(self.depth+1):
            nodes=[i for i,m in enumerate(masks) if m.bit_count()==level]
            calls=[]; raises=[]; edges=[]
            for i in nodes:
                terminal = lasts[i]==self.k-1
                if level==self.depth and not terminal:
                    self.boundary.append(i); continue
                if lasts[i]>=0:
                    calls.append(len(parent));edges.append(len(parent))
                    parent.append(i);child.append(-1);column.append(0)
                for claim in range(lasts[i]+1,self.k):
                    target=index[masks[i]|(1<<(claim-last-1))]
                    raises.append(len(parent));edges.append(len(parent))
                    parent.append(i);child.append(target);column.append(claim+1)
            self.levels.append(dict(nodes=idx(nodes),calls=idx(calls),raises=idx(raises),edges=idx(edges),actor=(actor+level)%2))
        self.parent=idx(parent);self.child=idx(child);self.column=idx(column)
        self.lasts=idx(lasts);self.actors=idx(acts);self.boundary=idx(self.boundary)
        self.e=len(parent)
        self.degrees=torch.bincount(self.parent,minlength=self.n).to(deal.dtype)
        self.offsets=torch.cat((self.degrees.new_zeros(1),self.degrees.cumsum(0)[:-1])).long()
        self.uniform=(1/self.degrees[self.parent]).view(1,-1,1).expand(1,-1,self.h)
        self.call_u=[];self.shared_calls=shared_calls;self.call_groups=[]
        if shared_calls:
            self.claim_u=(2*truth.permute(2,0,1)-1)*deal[None]
        for level in self.levels:
            ids=level['calls'];lasts=self.lasts[self.parent[ids]]
            if shared_calls:
                self.call_groups.append([(int(claim),ids[lasts==claim]) for claim in lasts.unique().cpu().tolist()])
                continue
            u=(2*truth[:,:,lasts].permute(2,0,1)-1)*(1 if level['actor']==1 else -1)
            self.call_u.append(u*deal[None])

    def normalize_strategy(self, q):
        sums=q.new_zeros((len(q),self.n,self.h))
        sums.index_add_(1,self.parent,q)
        scale=torch.where((sums>0)&(sums<1e-20),1e20,1.)
        denominator=torch.where(sums>0,sums*scale,torch.ones_like(sums))
        return torch.where(sums[:,self.parent]>0,
            (q*scale[:,self.parent])/denominator[:,self.parent],self.uniform)

    def reaches(self, p, x, y):
        r=[p.new_zeros((len(p),self.n,self.h)) for _ in range(2)]
        r[0][:,0]=x;r[1][:,0]=y
        for level in self.levels:
            ed=level['raises'];par=self.parent[ed];ch=self.child[ed];actor=level['actor']
            for seat in (0,1):
                r[seat][:,ch]=r[seat][:,par]*(p[:,ed] if seat==actor else 1)
        return r

    def backup(self,p,r,model=None,br=None,leaf_values=None):
        b=len(p);v=[p.new_zeros((b,self.n,self.h)) for _ in range(2)]
        q=[p.new_zeros((b,self.e,self.h)) for _ in range(2)]
        if len(self.boundary):
            assert (model is not None or leaf_values is not None) and br is None, 'Full BR requires terminal leaves'
            ids=self.boundary
            last=self.lasts[ids].expand(b,-1).reshape(-1)
            actor=(self.actor+self.depth)%2
            if leaf_values is not None:
                for seat in (0,1):v[seat][:,ids]=leaf_values[seat]
            else:
                values=model(last,r[0][:,ids].reshape(-1,self.h),r[1][:,ids].reshape(-1,self.h),actor)
                for seat in (0,1):
                    mass=r[1-seat][:,ids]@(self.d.T if seat==0 else self.d)
                    v[seat][:,ids]=values[seat].reshape(b,-1,self.h)*mass
        for depth in range(len(self.levels)-1,-1,-1):
            level=self.levels[depth];call=level['calls'];raise_=level['raises'];ed=level['edges'];actor=level['actor']
            par=self.parent[call]
            if self.shared_calls:
                for claim,ids in self.call_groups[depth]:
                    parents=self.parent[ids];u=self.claim_u[claim]*(1 if actor==1 else -1)
                    q[0][:,ids]=(r[1][:,parents]*(p[:,ids] if actor==1 else 1))@u.T
                    q[1][:,ids]=-(r[0][:,parents]*(p[:,ids] if actor==0 else 1))@u
            else:
                q[0][:,call]=torch.einsum('cij,bcj->bci',self.call_u[depth],r[1][:,par]*(p[:,call] if actor==1 else 1))
                q[1][:,call]=-torch.einsum('cij,bci->bcj',self.call_u[depth],r[0][:,par]*(p[:,call] if actor==0 else 1))
            for seat in (0,1):
                q[seat][:,raise_]=v[seat][:,self.child[raise_]]
                if br==seat and actor==seat:
                    work=p.new_full((b,self.n,self.h),-torch.inf)
                    work.scatter_reduce_(1,self.parent[ed][None,:,None].expand(b,-1,self.h),q[seat][:,ed],reduce='amax',include_self=True)
                    ids=torch.unique(self.parent[ed])
                    v[seat][:,ids]=work[:,ids]
                else:
                    v[seat].index_add_(1,self.parent[ed],q[seat][:,ed]*(p[:,ed] if actor==seat else 1))
        return v,q

    @torch.no_grad()
    def evaluate(self,p,x,y,all_nodes=False):
        assert not len(self.boundary)
        reach=self.reaches(p,x,y)
        v,_=self.backup(p,reach)
        br_all=[self.backup(p,reach,br=s)[0][s] for s in (0,1)]
        br=[z[:,0] for z in br_all]
        mass=(x*(y@self.d.T)).sum(1)
        best=[(z*r).sum(1)/mass for z,r in zip(br,(x,y))]
        ev=(v[0][:,0]*x).sum(1)/mass
        result=dict(gap_percent=50*(best[0]+best[1]),p1_win=50*(1-best[1]),p2_win=50*(1-best[0]),ev=ev,
                    values=(v[0][:,0]/(y@self.d.T).clamp_min(1e-30),v[1][:,0]/(x@self.d).clamp_min(1e-30)),
                    br_values=(br[0]/(y@self.d.T).clamp_min(1e-30),br[1]/(x@self.d).clamp_min(1e-30)))
        if all_nodes:result.update(reaches=reach,node_values=v,node_br=br_all)
        return result

    @torch.no_grad()
    def solve(self,x,y,updates=512,model=None,tolerance=None,max_updates=None,callback=None,sample_iteration=None,graph=True,
              sample_iterations=None,observer=None,observe_every=0,compute_values=True,evaluate_result=True,
              return_iterate_values=False):
        if not evaluate_result and (tolerance is not None or callback is not None):
            raise ValueError('Convergence checks and callbacks require evaluation')
        b=len(x);p=self.uniform.expand(b,-1,-1).clone();reg=torch.zeros_like(p);average=torch.zeros_like(p)
        target=[torch.zeros_like(x),torch.zeros_like(y)];chosen=None
        limit=max_updates or updates
        counter=p.new_zeros(())
        masks=[(self.actors[self.parent]==seat).nonzero().flatten() for seat in (0,1)]
        def step():
            # Alternating CFR+; exact counterfactual reach backups for both seats.
            for seat in (0,1):
                r=self.reaches(p,x,y);v,q=self.backup(p,r,model=model)
                mask=masks[seat]
                reg[:,mask]=(reg[:,mask]+q[seat][:,mask]-v[seat][:,self.parent[mask]]).clamp_min(0)
                p.copy_(self.normalize_strategy(reg))
            r=self.reaches(p,x,y)
            own=torch.where(self.actors[self.parent][None,:,None]==0,r[0][:,self.parent],r[1][:,self.parent])
            counter.add_(1)
            average.add_(counter*own*p)
            if (model is not None or return_iterate_values) and compute_values:
                v,_=self.backup(p,r,model=model)
                target[0].add_(counter*v[0][:,0]/(y@self.d.T).clamp_min(1e-30))
                target[1].add_(counter*v[1][:,0]/(x@self.d).clamp_min(1e-30))
        captured=None
        if graph and self.device.type=='cuda':
            stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):step()
            torch.cuda.current_stream().wait_stream(stream)
            p.copy_(self.uniform);reg.zero_();average.zero_();counter.zero_()
            for z in target:z.zero_()
            captured=torch.cuda.CUDAGraph()
            with torch.cuda.graph(captured):step()
            p.copy_(self.uniform);reg.zero_();average.zero_();counter.zero_()
            for z in target:z.zero_()
        if sample_iterations is not None:
            sample_iterations=torch.as_tensor(sample_iterations,device=self.device,dtype=torch.long)
            if sample_iterations.shape!=(b,) or bool(((sample_iterations<1)|(sample_iterations>limit)).any()):
                raise ValueError('One valid sampled iteration per independent root is required')
            chosen=torch.zeros_like(p)
        for it in range(1,limit+1):
            if captured is None:step()
            else:captured.replay()
            if sample_iteration==it: chosen=p.clone()
            if sample_iterations is not None:
                chosen.copy_(torch.where((sample_iterations==it)[:,None,None],p,chosen))
            if observer is not None and observe_every and it%observe_every==0:
                observer(it,p,self.reaches(p,x,y))
            if it>=updates and (it==limit or it%updates==0):
                avg=self.normalize_strategy(average)
                result=self.evaluate(avg,x,y) if model is None and (callback is not None or tolerance is not None) else {}
                if callback:callback(it,result)
                if tolerance is None or float(result['gap_percent'].max())<=tolerance:break
        avg=self.normalize_strategy(average)
        result=(self.evaluate(avg,x,y) if evaluate_result else {}) if model is None else (
            dict(values=tuple(z/(it*(it+1)/2) for z in target)) if compute_values else {})
        if return_iterate_values and compute_values:
            result['values']=tuple(z/(it*(it+1)/2) for z in target)
        result.update(policy=avg,updates=it,sampled_policy=chosen)
        return result


class ValueNet(nn.Module):
    def __init__(self,deal,truth,counts,width=128,residual=False):
        super().__init__();self.residual=residual
        self.register_buffer('deal',deal);self.register_buffer('truth',truth);self.register_buffer('counts',counts)
        h=len(counts);self.h=h;self.k=truth.shape[-1]
        features=torch.cat([(counts==n).float() for n in (1,2,3,4)]+[
            (counts.ge(2).sum(1)>=1).float()[:,None],(counts.ge(2).sum(1)>=2).float()[:,None],
            counts.ge(3).any(1).float()[:,None]],1)
        self.register_buffer('hand_features',features)
        size=self.k+1+1+4*h+2*features.shape[1]
        self.trunk=nn.Sequential(nn.Linear(size,width),nn.ReLU(),nn.Linear(width,width),nn.ReLU())
        self.head0=nn.Linear(width,h);self.head1=nn.Linear(width,h)
        if residual:self.mean=nn.Linear(width,1)

    def marginals(self,x,y):
        m0=x*(y@self.deal.T);m1=y*(x@self.deal)
        return normalize(m0),normalize(m1)

    def forward(self,last,x,y,actor):
        x,y=normalize(x),normalize(y);m0,m1=self.marginals(x,y)
        t=self.truth[:,:,last.clamp_min(0)].permute(2,0,1)
        f0=(t*self.deal[None]*y[:,None]).sum(2)/(y@self.deal.T).clamp_min(1e-30)
        f1=(t*self.deal[None]*x[:,:,None]).sum(1)/(x@self.deal).clamp_min(1e-30)
        exists=(last>=0)[:,None];f0=f0*exists;f1=f1*exists
        a=actor.expand(len(x)).float()[:,None] if torch.is_tensor(actor) else x.new_full((len(x),1),float(actor))
        f=torch.cat((nn.functional.one_hot(last+1,self.k+1).float(),a,x,y,f0,f1,m0@self.hand_features,m1@self.hand_features),1)
        z=self.trunk(f);v0=self.head0(z).tanh();v1=self.head1(z).tanh()
        if self.residual:
            mean=self.mean(z).tanh()
            v0=mean+v0-(v0*m0).sum(1,keepdim=True)
            v1=-mean+v1-(v1*m1).sum(1,keepdim=True)
        else:
            shift=((v0*m0).sum(1)+(v1*m1).sum(1))[:,None]/2
            v0=v0-shift;v1=v1-shift
        scale=torch.maximum(v0.abs().amax(1),v1.abs().amax(1)).clamp_min(1)[:,None]
        v0,v1=v0/scale,v1/scale
        # Final claim is an exact forced call; no learning target is needed there.
        forced=last==self.k-1
        sign=2*a-1
        c0=sign*(2*f0-1);c1=-sign*(2*f1-1)
        return torch.where(forced[:,None],c0,v0),torch.where(forced[:,None],c1,v1)
