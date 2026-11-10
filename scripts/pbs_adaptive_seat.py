"""Stream a shared four-ply opening; batch manageable deeper later subgames."""
import gc,time
import torch
from scripts.pbs_seat_search import SeatSearch
from scripts.pbs_fixed_seat import LeafService
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs18_value_v2 import valid_range


class DeepEngine:
    def __init__(self,tree,net,batch=1,values=True,refresh=4):
        self.tree,self.net,self.values,self.refresh=tree,net,values,refresh
        self.batch=batch
        self.leaf=LeafService(net,tree.lasts[tree.boundary].expand(batch,-1).reshape(-1),(tree.actor+tree.depth)%2)
        self.masks=[(tree.actors[tree.parent]==s).nonzero().flatten() for s in (0,1)]
        self.slot=0;self.fresh=True

    def counterfactual(self,last,x,y,actor):return self.leaf(x,y,self.slot,self.fresh)

    @torch.no_grad()
    def run(self,x,y,updates,draws=None,observer=None,log=None,capture=None):
        tree=self.tree;b=len(x);assert b==self.batch
        p=tree.uniform.expand(b,-1,-1).clone();reg=torch.zeros_like(p)
        chosen=None if observer is not None else torch.zeros_like(p)
        mass=((y@tree.d.T).clamp_min(1e-30),(x@tree.d).clamp_min(1e-30))
        targets=[torch.zeros_like(x),torch.zeros_like(y)]
        self.leaf.clear();start=time.perf_counter()
        if draws is None:draws=torch.full((b,),updates,device=x.device)
        limit=updates if self.values or observer else int(draws.max())
        query_times=capture.schedule(updates,self.refresh) if capture and capture.enabled and self.values else set()
        for it in range(1,limit+1):
            self.fresh=(it-1)%self.refresh==0
            for s in (0,1):
                self.slot=s;reach=tree.reaches(p,x,y)
                if it in query_times and len(tree.boundary):
                    # Uniform public boundary samples; reached queries come from self play.
                    pick=torch.randint(len(tree.boundary),(min(32,len(tree.boundary)),),device=x.device,generator=capture.generator)
                    ids=tree.boundary[pick]
                    xx=valid_range(reach[0][:,ids].reshape(-1,tree.h));yy=valid_range(reach[1][:,ids].reshape(-1,tree.h))
                    legal=(xx*(yy@tree.d.T)).sum(1)>0
                    q=dict(last=tree.lasts[ids].repeat(b),actor=torch.full((b*len(ids),),(tree.actor+tree.depth)%2,device=x.device,dtype=torch.long),
                        x=xx,y=yy,query_kind=torch.zeros(b*len(ids),device=x.device,dtype=torch.long),
                        query_phase=torch.full((b*len(ids),),s,device=x.device,dtype=torch.long))
                    capture.record({k:v[legal].cpu() for k,v in q.items()})
                if s==0 and self.values:
                    v,q=tree.backup(p,reach,model=self if len(tree.boundary) else None)
                    for seat in (0,1):targets[seat].add_((it-1)*v[seat][:,0]/mass[seat])
                    vs,qs=v[0],q[0]
                    del v,q
                else:vs,qs=tree.backup_seat(p,reach,s,model=self if len(tree.boundary) else None)
                ix=self.masks[s]
                reg[:,ix]=(reg[:,ix]+qs[:,ix]-vs[:,tree.parent[ix]]).clamp_min(0)
                del reach,vs,qs
                p=tree.normalize_strategy(reg)
            if observer is not None:observer(it,p)
            else:chosen.copy_(torch.where((draws==it)[:,None,None],p,chosen))
            if log and (it==1 or it%32==0):log(kind='deep_search',last=tree.last,depth=tree.depth,update=it,updates=limit,seconds=time.perf_counter()-start)
        if self.values:
            self.fresh=True;self.slot=0
            reach=tree.reaches(p,x,y);v,_=tree.backup(p,reach,model=self if len(tree.boundary) else None)
            for s in (0,1):targets[s].add_(limit*v[s][:,0]/mass[s])
        self.leaf.clear()
        return dict(sampled_policy=chosen,values=tuple(z/(limit*(limit+1)/2) for z in targets),trace=None)


class AdaptiveSearch(SeatSearch):
    def __init__(self,*args,root_updates=512,deep_updates=512,**kwargs):
        super().__init__(*args,**kwargs);self.root_updates=root_updates;self.deep_updates=deep_updates
        self.deep_engine=None;self.log=None

    def depth(self,last):
        remaining=self.t.shape[-1]-last-1
        return 4 if last<0 else min(6,remaining) if remaining<=8 else 4 if remaining<=16 else 2

    def tree(self,last,actor):
        key=(last,actor)
        if key not in self.trees:self.trees[key]=SharedMassTree(self.d,self.t,last,actor,depth=self.depth(last),shared_calls=True)
        return self.trees[key]

    def batch(self,last,actor):
        if self.depth(last)>2:return 1 if last<0 else 4 if self.depth(last)==4 else 8
        return super().batch(last,actor)

    def clear(self):
        self.deep_engine=None
        super().clear()

    @torch.no_grad()
    def solve(self,last,actor,x,y,updates,draws=None,values=True,trace=False,**kw):
        if self.depth(last)<=2:return super().solve(last,actor,x,y,updates,draws,values,trace,**kw)
        assert not trace,'Deep opening must stream selected policies'
        tree=self.tree(last,actor);self.clear();rows=[];cap=self.batch(last,actor)
        count=min(updates,self.root_updates if last<0 else self.deep_updates)
        # Caller must sample from the actual configured update budget.
        if draws is not None:assert int(draws.max())<=count
        for begin in range(0,len(x),cap):
            xx=x[begin:begin+cap];yy=y[begin:begin+cap]
            engine=DeepEngine(tree,self.net,len(xx),values,self.refresh_interval)
            rows.append(engine.run(xx,yy,count,None if draws is None else draws[begin:begin+cap],capture=self.capture))
        return dict(sampled_policy=torch.cat([z['sampled_policy'] for z in rows]),
            values=tuple(torch.cat([z['values'][s] for z in rows]) for s in (0,1)),trace=None)

    def budget(self,last,updates):return min(updates,self.root_updates if last<0 else self.deep_updates) if self.depth(last)>2 else updates

    @torch.no_grad()
    def stream_opening(self,draws,updates,callback,values=False,log=None):
        self.clear();tree=self.tree(-1,0);root=self.d.new_full((1,len(self.d)),1/len(self.d))
        updates=self.budget(-1,updates);assert int(draws.max())<=updates
        groups={int(i):torch.where(draws==i)[0] for i in torch.unique(draws).tolist()}
        def observer(it,p):
            if it in groups:callback(groups[it],p,None)
        engine=DeepEngine(tree,self.net,1,values,self.refresh_interval)
        result=engine.run(root,root,updates,observer=observer,log=log,capture=self.capture)
        del engine;gc.collect();torch.cuda.empty_cache() if self.d.is_cuda else None
        return result
