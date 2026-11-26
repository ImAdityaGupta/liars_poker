"""Same growing solver, with read-only capture of actual iterate inputs.

The old solver remains untouched and resumable. Captures never modify a policy,
regret, reach buffer, or gadget; they label inputs later via independent solves.
"""
import gc,time
from types import SimpleNamespace
import torch
from scripts.pbs_sog import SOGSearch,SOGEngine,Solution,transfer_growth,retain_growth_state
from scripts.pbs_gsg_search import GSGTree,select_growth


class CapturingSearch(SOGSearch):
    def __init__(self,*args,on_iterate=None,capture_points=8,**kwargs):
        super().__init__(*args,**kwargs);self.on_iterate=on_iterate;self.capture_points=capture_points

    @torch.no_grad()
    def solve(self,history,x,y,*,summary=None,updates=None,grow=True):
        last=history.bit_length()-1;actor=history.bit_count()%2
        if summary is not None:
            assert history==summary.history
            roots=[torch.ones_like(x)/x.shape[-1],torch.ones_like(y)/y.shape[-1]]
            roots[summary.seat]=summary.own;x,y=roots
        protected=summary.seat if summary is not None else None
        optout=summary.opponent_value if summary is not None else None
        remaining=self.t.shape[-1]-last-1;terminal=remaining<=self.terminal_cutoff
        depth=max(2,2*((remaining+1)//2) if terminal else 2)
        extensions=[];old=None;used=0;stages=[];start=time.perf_counter()
        passes=self.passes if grow and not terminal else 0
        capture_seconds=0.;captures=0
        for stage in range(passes+1):
            tree=GSGTree(self.t.shape[-1],last,actor,self.d.device,depth,extensions)
            e=SOGEngine(tree,self.d,self.t,len(x),net=self.net,refresh=self.refresh,
                       protected=protected,graph=self.graph,leaf_chunk=self.leaf_chunk)
            e.compile(x,y,optout)
            if old is not None:transfer_growth(old,e);del old;gc.collect()
            final_count=updates or self.updates
            count=final_count if stage==passes else self.selection_updates
            # Uniform spacing over the final phase, excluding the post-final
            # strategy that will not actually query the network in this solve.
            stops={min(v,count) for v in range(128,count+128,128)}
            capture_at=set()
            if self.on_iterate and stage==passes and not terminal:
                capture_at={max(1,count*i//(self.capture_points+1)) for i in range(1,self.capture_points+1)}
                # Align to refresh boundaries; the following update is a fresh query.
                capture_at={min(count-1,v-v%self.refresh) for v in capture_at if v<count}
                capture_at.discard(0);stops|=capture_at
            begin=0
            for stop in sorted(stops):
                e.advance(stop-begin);begin=stop
                if stop in capture_at:
                    tic=time.perf_counter();reach=e.reaches(e.p,*e.entered())
                    self.on_iterate(SimpleNamespace(e=e,history=history,reach=reach),int(e.counter))
                    del reach;capture_seconds+=time.perf_counter()-tic;captures+=1
                if self.progress:self.progress(dict(history=str(history),batch=len(x),last=last,
                    growth_stage=stage,edges=tree.e,update=stop,updates=count,seconds=time.perf_counter()-start))
            if stage==passes:break
            p,reach,values,br=e.inspect();ids=tree.boundary
            mass=((reach[0][:,ids]@self.d)*reach[1][:,ids]).sum(-1)
            mass=mass+.01*mass.sum(1,keepdim=True)/max(1,len(ids))
            new,cost,detail=select_growth(tree,mass,torch.zeros_like(mass),
                self.extra_edges*(stage+1)//max(1,passes)-used,self.max_depth,share=0.)
            extensions.extend(new);used+=cost;stages.append(dict(edges=tree.e,added=cost,updates=count,**detail))
            del p,reach,values,br
            if not new:break
            old=retain_growth_state(e);e.close();del e;gc.collect()
        if stage<passes:e.advance(updates or self.updates)
        e.close();result=Solution(e,history,protected)
        result.metrics=dict(seconds=time.perf_counter()-start,edges=tree.e,nodes=tree.n,
            updates=int(e.counter),stages=stages,terminal=terminal,captures=captures,capture_seconds=capture_seconds)
        entering=e.entered(average=True);joint=((entering[0]@self.d)*entering[1]).sum(-1)
        brsum=sum((result.br[s][:,0]*entering[s]).sum(-1) for s in (0,1))
        result.metrics['entered_leaf_game_gap_mean']=float((brsum/joint.clamp_min(1e-30)).mean())
        if protected is not None:
            prior=((e.base[0]@self.d)*e.base[1]).sum(-1)
            result.metrics['guard_entry_mean']=float((joint/prior.clamp_min(1e-30)).mean())
        return result
