"""Local PBS search for the historical 30-claim game; no full-game tree."""
from collections import OrderedDict
from math import comb
import time
import numpy as np
import torch
from liars_poker.core import possible_starting_hands
from liars_poker.env import rules_for_spec
from liars_poker.training.cfr_plus_30 import SPEC
from scripts.pbs18_core import Tree, normalize
from scripts.pbs18_value_v2 import FeatureValueNet, valid_range


def game30(device='cpu'):
    spec=SPEC; rules=rules_for_spec(spec); hands=list(possible_starting_hands(spec))
    counts=np.array([[h.count(r) for r in range(1,6)] for h in hands])
    d=np.zeros((len(hands),len(hands)))
    for i,x in enumerate(counts):
        for j,y in enumerate(counts):
            if np.any(x+y>4):continue
            d[i,j]=np.prod([comb(4,int(n)) for n in x])/comb(20,3)
            d[i,j]*=np.prod([comb(4-int(n),int(m)) for n,m in zip(x,y)])/comb(17,3)
    truth=np.array([[[rules.claim_holds(k,np.r_[0,x+y]) for k in range(len(rules.claims))]
                    for y in counts] for x in counts])
    assert d.shape==(35,35) and truth.shape==(35,35,30) and abs(d.sum()-1)<1e-12
    return tuple(torch.tensor(v,device=device,dtype=torch.float32) for v in (d,truth,counts))


class FastValue(FeatureValueNet):
    """Identical features, cached constant truth projection, bounded inference chunks."""
    def __init__(self,d,t,c,width=512,chunk=8192):
        super().__init__(d,t,c,width=width,rich=True)
        self.chunk=chunk
        self.register_buffer('truth_projection',(t*d[:,:,None]).reshape(self.h,-1),persistent=False)

    def features(self,last,x,y,actor):
        x=valid_range(x);y=valid_range(y)
        a=actor.expand(len(x)) if torch.is_tensor(actor) else x.new_full((len(x),),actor)
        swap=(a==1)[:,None];x,y=torch.where(swap,y,x),torch.where(swap,x,y)
        f0=(y@self.truth_projection).reshape(-1,self.h,self.k)/(y@self.deal.T).clamp_min(1e-30)[:,:,None]
        f1=(x@self.truth_projection).reshape(-1,self.h,self.k)/(x@self.deal).clamp_min(1e-30)[:,:,None]
        f=torch.cat((torch.nn.functional.one_hot(last+1,self.k+1).float(),x,y,x.sqrt(),y.sqrt(),
                     torch.log(x.clamp_min(1e-6))/14,torch.log(y.clamp_min(1e-6))/14,
                     f0.flatten(1),f1.flatten(1)),1)
        return f,x,y,swap

    def forward(self,last,x,y,actor):
        if len(x)<=self.chunk:return super().forward(last,x,y,actor)
        parts=[super(FastValue,self).forward(last[i:i+self.chunk],x[i:i+self.chunk],y[i:i+self.chunk],
                    actor[i:i+self.chunk] if torch.is_tensor(actor) and actor.ndim else actor)
               for i in range(0,len(x),self.chunk)]
        return tuple(torch.cat([p[s] for p in parts]) for s in (0,1))


class Engine:
    def __init__(self,tree,net,batch,values=True,graph=True):
        self.tree=tree;self.net=net;self.values=values;b=batch;h=tree.h
        self.x=tree.d.new_full((b,h),1/h);self.y=self.x.clone()
        self.p=tree.uniform.expand(b,-1,-1).clone();self.reg=torch.zeros_like(self.p)
        self.avg=torch.zeros_like(self.p);self.chosen=torch.zeros_like(self.p)
        self.targets=[torch.zeros_like(self.x) for _ in (0,1)]
        self.draws=torch.ones(b,device=tree.device,dtype=torch.long)
        self.counter=torch.zeros((),device=tree.device)
        self.masks=[(tree.actors[tree.parent]==s).nonzero().flatten() for s in (0,1)]
        self.graph=None
        if graph and tree.device.type=='cuda':
            stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):self.step()
            torch.cuda.current_stream().wait_stream(stream);self.reset()
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):self.step()
            self.reset()

    def reset(self):
        self.p.copy_(self.tree.uniform);self.reg.zero_();self.avg.zero_();self.chosen.zero_();self.counter.zero_()
        for v in self.targets:v.zero_()

    def step(self):
        tree=self.tree;model=self.net if len(tree.boundary) else None
        for s in (0,1):
            r=tree.reaches(self.p,self.x,self.y);v,q=tree.backup(self.p,r,model=model)
            # The next iteration's first backup is the previous iteration's
            # post-update target. Reuse it instead of a third neural backup.
            if s==0 and self.values:
                for player,mass in enumerate((self.y@tree.d.T,self.x@tree.d)):
                    self.targets[player].add_(self.counter*v[player][:,0]/mass.clamp_min(1e-30))
            ix=self.masks[s]
            regret_q=tree.regret_q(q[s]) if hasattr(tree,'regret_q') else q[s]
            self.reg[:,ix]=(self.reg[:,ix]+regret_q[:,ix]-v[s][:,tree.parent[ix]]).clamp_min(0)
            self.p.copy_(tree.normalize_strategy(self.reg))
        r=tree.reaches(self.p,self.x,self.y);self.counter.add_(1)
        own=torch.where(tree.actors[tree.parent][None,:,None]==0,r[0][:,tree.parent],r[1][:,tree.parent])
        self.avg.add_(self.counter*own*self.p)
        self.chosen.copy_(torch.where((self.counter==self.draws)[:,None,None],self.p,self.chosen))

    @torch.no_grad()
    def run(self,x,y,updates,draws=None,trace=False):
        n=len(x);self.x[:n].copy_(x);self.y[:n].copy_(y)
        self.x[n:].copy_(x[-1:]);self.y[n:].copy_(y[-1:])
        self.draws.fill_(updates)
        if draws is not None:self.draws[:n].copy_(draws)
        self.reset();policies=[]
        limit=updates if self.values or trace or draws is None else int(draws.max())
        for _ in range(limit):
            if self.graph:self.graph.replay()
            else:self.step()
            if trace:policies.append(self.p[:n].clone())
        if self.values:
            r=self.tree.reaches(self.p,self.x,self.y)
            v,_=self.tree.backup(self.p,r,model=self.net if len(self.tree.boundary) else None)
            for s,mass in enumerate((self.y@self.tree.d.T,self.x@self.tree.d)):
                self.targets[s].add_(limit*v[s][:,0]/mass.clamp_min(1e-30))
        average_normalizer=getattr(self.tree,'normalize_average',self.tree.normalize_strategy)
        return dict(sampled_policy=self.chosen[:n].clone(),policy=average_normalizer(self.avg)[:n],
                    values=tuple(z[:n].clone()/(limit*(limit+1)/2) for z in self.targets),
                    trace=torch.cat(policies) if trace else None)


class Search:
    engine_class=Engine
    def __init__(self,d,t,net,leaf_budget=8192,max_batch=2048,graph=True,canonical_batch=None):
        self.d=d;self.t=t;self.net=net;self.leaf_budget=leaf_budget;self.max_batch=max_batch;self.graph=graph
        self.trees={};self.engines=OrderedDict();self.calls=0;self.rows=0;self.seconds=0.
        self.deduplicated_rows=0
        self.canonical_batch=canonical_batch
        if canonical_batch is not None:
            assert canonical_batch>0 and canonical_batch & (canonical_batch-1)==0

    def tree(self,last,actor):
        key=(last,actor)
        if key not in self.trees:self.trees[key]=Tree(self.d,self.t,last,actor,depth=2)
        return self.trees[key]

    def batch(self,last,actor):
        canonical=self.numerical_batch(last,actor)
        if canonical is not None:return canonical
        tree=self.tree(last,actor)
        cap=min(self.max_batch,max(1,self.leaf_budget//max(1,len(tree.boundary))))
        return 2**int(np.floor(np.log2(cap)))

    def numerical_batch(self,last,actor):
        return self.canonical_batch

    def clear(self):
        self.engines.clear()
        if self.d.device.type=='cuda':torch.cuda.empty_cache()

    @torch.no_grad()
    def solve(self,last,actor,x,y,updates,draws=None,values=True,trace=False,dedup=True):
        tree=self.tree(last,actor);chunk=self.batch(last,actor);results=[];start=time.perf_counter()
        if dedup and not trace and len(x)>=8:
            unique,inverse=torch.unique(torch.cat((x,y),1),dim=0,return_inverse=True)
            if len(unique)*4<=len(x):
                self.deduplicated_rows+=len(x)-len(unique)
                selected=x.new_empty((len(x),tree.e,tree.h));values_out=[torch.empty_like(x),torch.empty_like(y)]
                # Trace only a bounded number of unique roots at once. Iteration
                # choices and target multiplicities are unchanged by this reuse.
                trace_batch=max(1,min(chunk,(256*2**20)//max(1,updates*tree.e*tree.h*4)))
                wanted=torch.full((len(x),),updates,device=x.device,dtype=torch.long) if draws is None else draws
                for begin in range(0,len(unique),trace_batch):
                    end=min(len(unique),begin+trace_batch);u=unique[begin:end]
                    result=self.solve(last,actor,u[:,:tree.h],u[:,tree.h:],updates,values=values,trace=True,dedup=False)
                    ids=((inverse>=begin)&(inverse<end)).nonzero().flatten();which=inverse[ids]-begin
                    selected[ids]=result['trace'][(wanted[ids]-1)*len(u)+which]
                    for s in (0,1):values_out[s][ids]=result['values'][s][which]
                return dict(sampled_policy=selected,values=tuple(values_out),trace=None)
        if trace:assert len(x)<=chunk
        for begin in range(0,len(x),chunk):
            end=min(len(x),begin+chunk);b=self.numerical_batch(last,actor) or 2**int(np.ceil(np.log2(end-begin)))
            key=(last,actor,b,values)
            if key not in self.engines:
                while len(self.engines)>=3:self.engines.popitem(last=False)
                self.engines[key]=self.engine_class(tree,self.net,b,values,self.graph)
            engine=self.engines.pop(key);self.engines[key]=engine
            results.append(engine.run(x[begin:end],y[begin:end],updates,
                           None if draws is None else draws[begin:end],trace))
        self.calls+=1;self.rows+=len(x);self.seconds+=time.perf_counter()-start
        return dict(sampled_policy=torch.cat([r['sampled_policy'] for r in results]),
                    values=tuple(torch.cat([r['values'][s] for r in results]) for s in (0,1)),
                    trace=results[0]['trace'] if trace else None)


def new_model(d,t,c,width=512):
    model=FastValue(d,t,c,width=width).to(d.device)
    torch.nn.init.zeros_(model.trunk[-1].weight);torch.nn.init.zeros_(model.trunk[-1].bias)
    return model.eval()
