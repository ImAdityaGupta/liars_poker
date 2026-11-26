"""Batched exact restricted BR to a saved deterministic opening.

No defender solve, Monte Carlo values, or omniscient handwise maximization.
Opponent reach is propagated once. Terminal contractions are GEMMs grouped by
claim; maxima are over actions AFTER summing over the defender's hidden hand.
Unknown defender decisions are unavailable to this restricted attacker, and
unknown attacker decisions are forced CALL. The resulting score is an exact
score of a legal complete attacker, not the full-game best response.
"""
import time
import numpy as np
import torch


class CachedOpeningAttack:
    def __init__(self, plan, d, truth, defender, *, chunk=16384, dtype=torch.float32):
        self.plan, self.seat, self.chunk = plan, defender, chunk
        self.device, self.dtype = d.device, dtype
        n=len(plan.index); h=d.shape[1-defender]
        masks=[0]*n
        for mask,node in plan.index.items(): masks[node]=mask
        assert plan.history==0
        depth=np.fromiter((m.bit_count() for m in masks),dtype=np.int64)
        last=np.fromiter((m.bit_length()-1 for m in masks),dtype=np.int64)
        degree=plan.degrees.numpy(); column=plan.columns.numpy()
        parent=np.repeat(np.arange(n),degree)
        child=np.full(len(parent),-1,dtype=np.int64)
        rr=np.flatnonzero(column)
        child[rr]=[plan.index[masks[parent[e]] | (1 << (int(column[e])-1))] for e in rr]
        self.n,self.h,self.masks=n,h,masks
        put=lambda a:torch.as_tensor(a,device=self.device,dtype=torch.long)
        self.parent,self.child,self.column,self.local=map(put,(parent,child,column,plan.local.numpy()))
        self.last,self.degrees=put(last),put(degree)
        self.levels=[]
        for level in range(int(depth.max())+1):
            nodes=np.flatnonzero(depth==level);edges=np.flatnonzero(depth[parent]==level)
            raises=edges[column[edges]>0];calls=edges[column[edges]==0]
            groups=[(int(c),put(calls[last[parent[calls]]==c])) for c in np.unique(last[parent[calls]])]
            boundary=nodes[degree[nodes]==0]
            terminal_groups=[(int(c),put(boundary[last[boundary]==c])) for c in np.unique(last[boundary])]
            self.levels.append(dict(actor=level%2,nodes=put(nodes),edges=put(edges),raises=put(raises),
                                    calls=groups,frontier=terminal_groups))
        deal=d.to(dtype);deal=deal/deal.sum()
        t=truth.to(dtype).permute(2,0,1)
        # Matrices have defender hand as row, attacker hand as column.
        if defender==1:deal=deal.T;t=t.transpose(1,2)
        self.true=(deal[None]*t).contiguous();self.false=(deal[None]*(1-t)).contiguous()
        self.p=plan.p[defender][0].to(device=self.device,dtype=dtype,copy=True)
        # Normalize exactly as the live stable responder does. Do not change the saved policy.
        for level in self.levels:
            if level['actor']!=defender:continue
            nodes=level['nodes'];ee=level['edges']
            if not len(ee):continue
            mass=self.p.new_zeros(len(nodes),self.p.shape[1])
            for sl in ee.split(chunk):mass.index_add_(0,self.parent[sl]-nodes[0],self.p[self.local[sl]])
            for sl in ee.split(chunk):self.p[self.local[sl]]/=mass[self.parent[sl]-nodes[0]].clamp_min(torch.finfo(dtype).tiny)

    def sync(self):
        if self.device.type=='cuda':torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def solve(self,log=None):
        self.sync();started=time.perf_counter()
        reach=self.p.new_zeros(self.n,self.p.shape[1]);reach[0]=1
        for level in self.levels:
            for ee in level['raises'].split(self.chunk):
                r=reach[self.parent[ee]]
                if level['actor']==self.seat:r=r*self.p[self.local[ee]]
                reach[self.child[ee]]=r
        self.sync();forward=time.perf_counter()-started
        value=self.p.new_zeros(self.n,self.h)
        actions=torch.zeros(self.n,self.h,dtype=torch.uint8,device=self.device)
        for depth in reversed(range(len(self.levels))):
            level=self.levels[depth];target=level['actor']==self.seat
            nodes=level['nodes'];ee=level['edges']
            # An attacker at a frontier CALLs. A defender frontier is never entered.
            if not target:
                for claim,ids in level['frontier']:
                    for ns in ids.split(self.chunk):value[ns]=reach[ns]@self.false[claim]
            if not len(ee):continue
            active=nodes[self.degrees[nodes]>0]
            if not target:value[active]=-torch.inf
            for claim,ids in level['calls']:
                for es in ids.split(self.chunk):
                    par=self.parent[es];mass=reach[par]
                    if target:mass=mass*self.p[self.local[es]]
                    value[par]=mass@(self.true[claim] if target else self.false[claim])
            for es in level['raises'].split(self.chunk):
                par=self.parent[es];ch=self.child[es];q=value[ch]
                if target:
                    # q already includes the target's probability in its reach.
                    value.index_add_(0,par,q)
                else:
                    allowed=self.degrees[ch]>0
                    q=torch.where(allowed[:,None],q,-torch.inf)
                    value.scatter_reduce_(0,par[:,None].expand_as(q),q,reduce='amax',include_self=True)
            if not target:
                # Smallest legal action wins a numerical tie. A second pass avoids
                # races and stores only a byte per information set/hand.
                choices=torch.full((len(nodes),self.h),255,dtype=torch.uint8,device=self.device)
                for es in level['raises'].split(self.chunk):
                    par=self.parent[es];ch=self.child[es]
                    best=(self.degrees[ch,None]>0)&(value[ch]>=value[par])
                    candidate=torch.where(best,self.column[es,None],255).to(torch.uint8)
                    choices.scatter_reduce_(0,(par-nodes[0])[:,None].expand_as(candidate),candidate,reduce='amin',include_self=True)
                for claim,ids in level['calls']:
                    for es in ids.split(self.chunk):
                        par=self.parent[es];q=reach[par]@self.false[claim]
                        choices[par-nodes[0]]=torch.where(q>=value[par],0,choices[par-nodes[0]])
                actions[active]=choices[active-nodes[0]]
            if log:
                self.sync();log(depth=depth,actor=level['actor'],nodes=len(nodes),seconds=time.perf_counter()-started)
        assert bool(torch.isfinite(value[0]).all())
        self.sync()
        result=dict(defender=self.seat,attacker_win=float(value[0].double().sum()),
                    forward_seconds=forward,seconds=time.perf_counter()-started,nodes=self.n,
                    edges=len(self.parent),chunk=self.chunk,dtype=str(self.dtype))
        result['defender_win']=1-result['attacker_win']
        self.actions=actions.cpu();self.root_values=value[0].cpu()
        return result
