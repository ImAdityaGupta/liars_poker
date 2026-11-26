"""Fixed CALL-leaf CFR+ with the final raise/CALL pair collapsed exactly.

All legal actions remain available within the free-action horizon. The final
raise's payoff is the following forced CALL, without allocating another node.
Deployment preserves pre-update linear iterate sampling and average beliefs.
"""
import gc
import time
from itertools import combinations
from types import SimpleNamespace
import torch
from scripts.pbs18_core import Tree
from scripts.pbs_terminal_solver import TerminalEngine, full_precision_matmul
from scripts.pbs_cfr_avg_numerics import tree_advantages


class CallTree(Tree):
    def __init__(self, deal, truth, last, actor, depth=4, extensions=()):
        self.d,self.t,self.last,self.actor=deal,truth,last,actor
        self.device=deal.device;self.h=len(deal);self.k=truth.shape[-1]
        self.depth=depth;self.remaining=self.k-last-1;self.shared_calls=True
        masks=[sum(1<<j for j in group) for size in range(min(depth-1,self.remaining)+1)
               for group in combinations(range(self.remaining),size)]
        # A public frontier can receive two additional free actions. Every
        # legal action remains available, and prefixes are shared across hands.
        self.extensions=tuple(map(int,extensions))
        if self.extensions:
            if depth%2:raise ValueError('Selective block frontiers must be even')
            extra=set()
            for m in self.extensions:
                if m.bit_count()!=depth or m>=1<<self.remaining:
                    raise ValueError('Extension is not a legal base frontier')
                extra.add(m)
                extra.update(m|(1<<j) for j in range(m.bit_length(),self.remaining))
            masks=list(set(masks)|extra);self.depth=depth+2
        masks.sort(key=lambda m:(m.bit_count(),m));self.masks=masks;self.n=len(masks)
        index={m:i for i,m in enumerate(masks)}
        lasts=[last if not m else last+m.bit_length() for m in masks]
        actors=[(actor+m.bit_count())%2 for m in masks]
        parent=[];child=[];columns=[];claims=[];callers=[];self.levels=[]
        def ids(a):return torch.tensor(a,device=deal.device,dtype=torch.long)
        for level in range(max(m.bit_count() for m in masks)+1):
            nodes=[i for i,m in enumerate(masks) if m.bit_count()==level]
            edges=[];calls=[];raises=[];ends=[]
            for node in nodes:
                if lasts[node]>=0:
                    edge=len(parent);edges.append(edge);calls.append(edge);ends.append(edge)
                    parent.append(node);child.append(-1);columns.append(0)
                    claims.append(lasts[node]);callers.append(actors[node])
                for claim in range(lasts[node]+1,self.k):
                    edge=len(parent);edges.append(edge);parent.append(node);columns.append(claim+1)
                    target=masks[node]|(1<<(claim-last-1))
                    if target not in index:
                        child.append(-1);claims.append(claim);callers.append(1-actors[node]);ends.append(edge)
                    else:
                        child.append(index[target]);claims.append(-1);callers.append(-1);raises.append(edge)
            self.levels.append(dict(nodes=ids(nodes),edges=ids(edges),calls=ids(calls),raises=ids(raises),ends=ids(ends),actor=(actor+level)%2))
        self.parent,self.child,self.column=map(ids,(parent,child,columns))
        self.lasts,self.actors=map(ids,(lasts,actors));self.boundary=ids([]);self.e=len(parent)
        self.terminal_claim,self.terminal_caller=map(ids,(claims,callers))
        self.degrees=torch.bincount(self.parent,minlength=self.n).to(deal.dtype)
        self.offsets=torch.cat((self.degrees.new_zeros(1),self.degrees.cumsum(0)[:-1])).long()
        self.uniform=(1/self.degrees[self.parent]).view(1,-1,1).expand(1,-1,self.h)
        self.claim_u=(2*truth.permute(2,0,1)-1)*deal[None]
        self.end_groups=[(claim,(self.terminal_claim==claim).nonzero().flatten()) for claim in range(max(last,0),self.k)]
        self.end_groups=[(c,i) for c,i in self.end_groups if len(i)]

    def backup_one(self,p,r,seat,br=False):
        v=p.new_zeros((len(p),self.n,self.h));q=torch.zeros_like(p)
        for claim,ids in self.end_groups:
            par=self.parent[ids];decision=self.actors[par]
            factor=r[:,par]*torch.where((decision!=seat)[None,:,None],p[:,ids],1.)
            u=self.claim_u[claim]
            z=factor@u.T if seat==0 else -(factor@u)
            q[:,ids]=z*(2*self.terminal_caller[ids]-1)[None,:,None]
        for level in reversed(self.levels):
            edges,raises=level['edges'],level['raises'];actor=level['actor']
            q[:,raises]=v[:,self.child[raises]]
            if br and actor==seat:
                work=torch.full_like(v,-torch.inf)
                work.scatter_reduce_(1,self.parent[edges][None,:,None].expand(len(p),-1,self.h),q[:,edges],reduce='amax',include_self=True)
                v[:,level['nodes']]=work[:,level['nodes']]
            else:v.index_add_(1,self.parent[edges],q[:,edges]*(p[:,edges] if actor==seat else 1.))
        return v,q

    def backup(self,p,r,model=None,br=None,leaf_values=None):
        assert model is None and leaf_values is None
        pairs=[self.backup_one(p,r[1-s],s,br==s) for s in (0,1)]
        return tuple([z[i] for z in pairs] for i in (0,1))


class CallDepthEngine(TerminalEngine):
    def __init__(self,tree,batch=1,graph=True):
        super().__init__(tree,batch,graph)
        self.phase_zero_opponent=self.x.new_zeros((batch,tree.n,tree.h))
        self.average_graph=None

    def backup(self,p,r,seat):return self.tree.backup_one(p,r,seat)

    def accumulate(self):
        tree=self.tree;t=self.counter+1
        r=tree.reaches(self.p,self.ones,self.ones)
        own=torch.where(self.actor_mask,r[0][:,tree.parent],r[1][:,tree.parent])
        self.sums.add_(t*own*self.p);del own
        self.phase_zero_opponent.copy_(r[1]*self.y[:,None])

    def update_regrets(self):
        tree=self.tree
        for seat in (0,1):
            opp=self.phase_zero_opponent if seat==0 else self.opponent_reach(self.p,seat)
            _,q=self.backup(self.p,opp,seat)
            adv=tree_advantages(tree,q,self.p);ids=self.masks[seat]
            self.reg[:,ids]=(self.reg[:,ids]+adv[:,ids]).clamp_min(0)
            del adv,q,opp
            self.p.copy_(tree.normalize_strategy(self.reg))
        self.counter.add_(1)

    def step(self,observer=None):
        self.accumulate()
        if observer is not None:observer(self.p,self.tree.normalize_strategy(self.sums))
        self.update_regrets()

    @full_precision_matmul
    def prepare(self,x,y):
        if self.graph is not None or not self.graph_requested or x.device.type!='cuda':return
        self.reset(x,y)
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):self.step()
        torch.cuda.current_stream().wait_stream(stream);self.reset(x,y)
        # Two reusable graphs allow pre-update sampling without falling back to
        # thousands of eager kernel launches on every observed iteration.
        self.average_graph=torch.cuda.CUDAGraph();self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.average_graph):self.accumulate()
        with torch.cuda.graph(self.graph,pool=self.average_graph.pool()):self.update_regrets()
        self.reset(x,y)

    @torch.no_grad()
    @full_precision_matmul
    def run(self,x,y,updates=512,draws=None,observer=None,values=False,log=None):
        assert len(x)==self.batch and updates>0
        self.prepare(x,y);self.reset(x,y)
        if draws is None:draws=torch.full((len(x),),updates,device=x.device,dtype=torch.long)
        assert bool(((draws>=1)&(draws<=updates)).all())
        wanted=set(draws.tolist());limit=updates if values or observer else int(draws.max())
        chosen=None if observer else torch.empty_like(self.p)
        belief=None if observer else torch.empty_like(self.p)
        begin=time.perf_counter()
        for it in range(1,limit+1):
            def observe(p,b):
                if observer:observer(it,p,b)
                else:
                    ids=torch.where(draws==it)[0];chosen[ids]=p[ids];belief[ids]=b[ids]
            if self.graph is not None:
                self.average_graph.replay()
                if it in wanted:observe(self.p,self.tree.normalize_strategy(self.sums))
                self.graph.replay()
            else:self.step(observe if it in wanted else None)
            if log and (it==1 or it%64==0):log(kind='call_depth_solve',last=self.tree.last,depth=self.tree.depth,update=it,updates=limit,seconds=time.perf_counter()-begin)
        result=dict(sampled_policy=chosen,belief_policy=belief)
        if values:
            result.update(self.tree.evaluate(self.tree.normalize_strategy(self.sums),x,y))
        return result


class LayerCallDepthEngine(CallDepthEngine):
    """Same CFR iterates, with contiguous per-layer regret and average updates.

    Updating one player must not center/normalize the other player's edges.
    Layers are contiguous, so no giant advanced-index copies are needed.
    """
    def __init__(self,tree,batch=1,graph=True):
        super().__init__(tree,batch,graph)
        self.layers=[]
        for level in tree.levels:
            if not len(level['edges']):continue
            start=int(level['edges'][0]);end=int(level['edges'][-1])+1
            first=int(level['nodes'][0]);degrees=tree.degrees[level['nodes']]
            parent=tree.parent[start:end]-first
            view=SimpleNamespace(n=len(degrees),h=tree.h,parent=parent,
                offsets=tree.offsets[level['nodes']]-start,
                uniform=(1/degrees[parent])[None,:,None].expand(1,-1,tree.h))
            self.layers.append((level['actor'],start,end,view))

    def accumulate(self):
        tree=self.tree;r=tree.reaches(self.p,self.ones,self.ones);weight=self.counter+1
        for actor,start,end,_ in self.layers:
            own=r[actor][:,tree.parent[start:end]]
            self.sums[:,start:end].add_(weight*own*self.p[:,start:end])
        self.phase_zero_opponent.copy_(r[1]*self.y[:,None])

    def update_regrets(self):
        for seat in (0,1):
            opp=self.phase_zero_opponent if seat==0 else self.opponent_reach(self.p,seat)
            _,q=self.backup(self.p,opp,seat)
            for actor,start,end,view in self.layers:
                if actor!=seat:continue
                p=self.p[:,start:end];reg=self.reg[:,start:end]
                adv=tree_advantages(view,q[:,start:end],p)
                reg.add_(adv).clamp_min_(0)
                p.copy_(Tree.normalize_strategy(view,reg))
            del q,opp
        self.counter.add_(1)


class CallDepthSearch:
    def __init__(self,d,t,depth=4,later_depth=None,batches=None,graph=True):
        self.d,self.t=d,t;self.opening_depth=depth;self.later_depth=later_depth or depth
        self.trees={};self.engine=None;self.key=None;self.graph=graph
        self.batches=batches or [(20,2),(36,4),(50,16),(60,64),(69,512)]

    def tree(self,last,actor):
        key=last,actor
        if key not in self.trees:self.trees[key]=CallTree(self.d,self.t,last,actor,self.opening_depth if last<0 else self.later_depth)
        return self.trees[key]

    def cap(self,last):return 1 if last<0 else next(b for end,b in self.batches if last<end)
    def budget(self,last,updates):return updates

    def clear(self):
        self.engine=None;self.key=None

    def _engine(self,last,actor,batch):
        key=last,actor,batch
        if key!=self.key:
            self.clear();gc.collect()
            if self.d.is_cuda:torch.cuda.empty_cache()
            self.engine=LayerCallDepthEngine(self.tree(last,actor),batch,graph=self.graph)
            self.key=key
        return self.engine

    def stream_opening(self,draws,updates,callback,values=False,log=None):
        groups={i:torch.where(draws==i)[0] for i in torch.unique(draws).tolist()}
        def observe(it,p,b):
            if it in groups:callback(groups[it],p,b)
        root=self.d.new_full((1,len(self.d)),1/len(self.d))
        engine=self._engine(-1,0,1)
        # Observe all requested iterations, with one shared initial solve.
        engine.run(root,root,updates,draws=draws,observer=observe,values=values,log=log)
        total=engine.sums[0,:self.t.shape[-1]]
        self.opening_policy=(total/total.sum(0,keepdim=True).clamp_min(1e-30)).detach().cpu()
        self.clear();gc.collect()
        if self.d.is_cuda:torch.cuda.empty_cache()

    def stream_blocks(self,last,actor,x,y,updates,draws,callback):
        if last==self.t.shape[-1]-1:
            p=self.tree(last,actor).uniform.expand(len(x),-1,-1)
            callback(0,len(x),p,p)
            return
        cap=self.cap(last)
        for begin in range(0,len(x),cap):
            end=min(len(x),begin+cap)
            r=self._engine(last,actor,end-begin).run(x[begin:end],y[begin:end],updates,draws[begin:end])
            callback(begin,end,r['sampled_policy'],r['belief_policy'])
            del r
