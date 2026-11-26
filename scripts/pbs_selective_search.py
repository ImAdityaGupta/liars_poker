"""Independent hybrid-guided 2+2 trees packed into a GPU forest.

Every action is present. The fixed guide chooses depth, never utilities.
Selection is per PBS/history, independent of other roots in the batch.
All nonterminal boundaries are at even depth, hence have the same actor.
"""
from itertools import combinations
import math,time
import torch
from scripts.pbs_broad_avg import BroadSearch,BroadAvgEngine
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs55_runtime import Opponent55
from scripts.pbs18_core import normalize


class ForestTree(SharedMassTree):
    def __init__(self,d,t,last,actor,histories,selected):
        self.d,self.t,self.last,self.actor=d,t,last,actor
        self.device=d.device;self.h=len(d);self.k=t.shape[-1];self.remaining=self.k-last-1
        self.depth=min(4,self.remaining);self.shared_calls=True;self.leaf_actor=actor
        sets=[]
        for extensions in selected:
            masks={0}
            for n in (1,2):masks.update(sum(1<<i for i in pair) for pair in combinations(range(self.remaining),n))
            for mask in extensions:
                for n in (1,2):masks.update(mask|sum(1<<i for i in pair) for pair in combinations(range(mask.bit_length(),self.remaining),n))
            sets.append(masks)
        descriptors=sorted(((m.bit_count(),r,m) for r,ss in enumerate(sets) for m in ss))
        index={(r,m):i for i,(_,r,m) in enumerate(descriptors)}
        self.masks=[m for _,_,m in descriptors];self.full_masks=[int(histories[r])|(m<<(last+1)) for _,r,m in descriptors]
        self.n=len(descriptors);parents=[];children=[];columns=[];levels=[];boundary=[]
        idx=lambda z:torch.tensor(z,device=d.device,dtype=torch.long)
        lasts=[last if not m else last+m.bit_length() for _,_,m in descriptors]
        for level in range(self.depth+1):
            nodes=[i for i,(depth,_,_) in enumerate(descriptors) if depth==level];calls=[];raises=[];edges=[]
            for i in nodes:
                _,root,mask=descriptors[i];end=lasts[i]==self.k-1
                if not end and (level==4 or (level==2 and mask not in selected[root])):
                    boundary.append(i);continue
                if lasts[i]>=0:
                    calls.append(len(parents));edges.append(len(parents));parents.append(i);children.append(-1);columns.append(0)
                for claim in range(lasts[i]+1,self.k):
                    raises.append(len(parents));edges.append(len(parents));parents.append(i)
                    children.append(index[root,mask|(1<<(claim-last-1))]);columns.append(claim+1)
            levels.append(dict(nodes=idx(nodes),calls=idx(calls),raises=idx(raises),edges=idx(edges),actor=(actor+level)%2))
        self.parent,self.child,self.column=idx(parents),idx(children),idx(columns);self.levels=levels
        self.lasts=idx(lasts);self.actors=idx([(actor+depth)%2 for depth,_,_ in descriptors]);self.boundary=idx(boundary)
        self.root_nodes=idx([index[r,0] for r in range(len(histories))]);self.node_root=idx([r for _,r,_ in descriptors]);self.edge_root=self.node_root[self.parent]
        self.e=len(parents);self.degrees=torch.bincount(self.parent,minlength=self.n).to(d.dtype)
        self.offsets=torch.cat((self.degrees.new_zeros(1),self.degrees.cumsum(0)[:-1])).long()
        self.uniform=(1/self.degrees[self.parent]).view(1,-1,1).expand(1,-1,self.h)
        self.claim_u=(2*t.permute(2,0,1)-1)*d[None];self.call_groups=[]
        for lev in levels:
            ids=lev['calls'];claims=self.lasts[self.parent[ids]]
            self.call_groups.append([(int(c),ids[claims==c]) for c in claims.unique().cpu().tolist()])
        assert all(descriptors[i][0]%2==0 for i in boundary)

    def reaches(self,p,x,y):
        r=[p.new_zeros((len(p),self.n,self.h)) for _ in range(2)]
        r[0][:,self.root_nodes]=x;r[1][:,self.root_nodes]=y
        for level in self.levels:
            ed=level['raises'];par=self.parent[ed];ch=self.child[ed]
            for s in (0,1):r[s][:,ch]=r[s][:,par]*(p[:,ed] if s==level['actor'] else 1)
        return r


@torch.no_grad()
def choose_extensions(d,last,actor,x,y,histories,proposal,k):
    n=len(x);remaining=k-last-1
    pairs=list(combinations(range(remaining),2));masks=[(1<<i)|(1<<j) for i,j in pairs]
    if remaining<=8:return [set(masks) for _ in histories],dict(proposal_seconds=0.,extended=sum(len(masks) for _ in histories))
    tick=time.perf_counter();p0=proposal.tensor_probabilities(histories,actor)
    first_hist=[int(h)|(1<<(last+1+i)) for h in histories for i in range(remaining-1)]
    p1=proposal.tensor_probabilities(first_hist,1-actor).reshape(n,remaining-1,len(d),k+1)
    ii=torch.tensor([i for i,j in pairs],device=d.device);jj=torch.tensor([j+last+2 for i,j in pairs],device=d.device)
    own,other=(x,y) if actor==0 else (y,x);deal=d if actor==0 else d.T
    first=own[:,None]*p0[:,:,last+2:last+remaining+1].transpose(1,2)
    compat=first@deal
    response=p1.permute(0,1,3,2)[:,ii,jj,:]
    masses=(compat[:,ii]*other[:,None]*response).sum(-1)
    mixed=(compat[:,ii]*other[:,None]*response*(1-response)).sum(-1)
    score=.75*normalize(masses)+.25*normalize(mixed)
    costs=[(remaining-j-1)+(remaining-j-1)*(remaining-j-2)//2 for i,j in pairs]
    output=[];scores=score.cpu().tolist()
    for row,h in zip(scores,histories):
        budget=max(256,len(pairs));selected=set();used=0
        # Deterministic coverage quota, unrelated to adjacent-rank distance.
        cover=sorted(range(len(pairs)),key=lambda z:((masks[z]^int(h))*6364136223846793005)&((1<<64)-1))
        ranked=sorted(range(len(pairs)),key=lambda z:row[z],reverse=True)
        for order,limit in ((cover,int(.2*budget)),(ranked,budget)):
            for q in order:
                if masks[q] in selected or costs[q]<=0 or used+costs[q]>limit:continue
                selected.add(masks[q]);used+=costs[q]
        output.append(selected)
    return output,dict(proposal_seconds=time.perf_counter()-tick,extended=sum(map(len,output)))


class SelectiveSearch(BroadSearch):
    requires_history=True
    def __init__(self,*args,proposal_path,**kwargs):
        super().__init__(*args,**kwargs);self.proposal=Opponent55(path=proposal_path,device=self.d.device)
        self.histories=None;self.forest=None;self.last_timing={}
    def set_histories(self,histories):self.histories=[int(v) for v in histories]
    def depth(self,last):return 4 if last<0 else min(4,self.t.shape[-1]-last-1)
    def batch(self,last,actor):
        if last<0:return 1
        n=self.t.shape[-1]-last-1
        nodes=1+n+n*(n-1)//2+max(256,n*(n-1)//2)
        return min(512,2**max(0,int(math.log2(max(1,300000//nodes)))))
    def budget(self,last,updates):return min(updates,self.opening_updates if last<0 else self.deep_updates)
    def tree(self,last,actor):
        if self.forest is not None and (last,actor)==(self.forest.last,self.forest.actor):return self.forest
        if last>=0:raise RuntimeError('Selective tree is defined by solve(history, PBS), not latest claim alone')
        return super().tree(last,actor)
    @torch.no_grad()
    def solve(self,last,actor,x,y,updates,draws=None,values=True,trace=False,**kw):
        if last<0:return super().solve(last,actor,x,y,updates,draws,values,trace,**kw)
        assert self.histories is not None and len(self.histories)==len(x)
        assert all(h.bit_length()-1==last and h.bit_count()%2==actor for h in self.histories)
        self.clear();tick=time.perf_counter()
        selected,timing=choose_extensions(self.d,last,actor,x,y,self.histories,self.proposal,self.t.shape[-1])
        tree=ForestTree(self.d,self.t,last,actor,self.histories,selected);self.forest=tree
        self.deep_engine=BroadAvgEngine(tree,self.net,1,self.refresh_interval,self.deep_graph,self.chunk,stable_numerics=self.stable_numerics)
        self.last_timing={**timing,'nodes':tree.n,'leaves':len(tree.boundary),'roots':len(x),'prepare_seconds':time.perf_counter()-tick}
        got=self.deep_engine.run(x[None],y[None],self.budget(last,updates),
            draws=(torch.full((1,len(x)),self.budget(last,updates),device=x.device,dtype=torch.long) if draws is None else draws[None]),
            values=values,trace=trace,capture=self.capture)
        got['values']=tuple(v[0] for v in got['values']);got['forest']=tree
        return got
