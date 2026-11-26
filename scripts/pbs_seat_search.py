"""Fixed-seat depth-two search, including experimental linear CFR-AVG."""
from functools import partial
import torch
from scripts.pbs_pipeline_runtime import ResearchRefreshEngine
from scripts.pbs_leaf_refresh import RefreshEngine
from scripts.pbs55_mixed_collection import BatchedSearch
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs18_core import normalize
from scripts.pbs55_query_learning import frontier_queries
from scripts.pbs_cfr_avg_numerics import linear_cfr_avg_difference, centered_advantages


class SeatEngine(ResearchRefreshEngine):
    def __init__(self,*args,capture=None,**kwargs):
        self.capture=capture;self.capture_times=set();self.real_rows=0;self.observing=False
        super().__init__(*args,**kwargs)

    def leaf_values(self,ranges,need):
        net=self.net;rx,ry=ranges;x,y=valid_range(rx),valid_range(ry)
        mass0,mass1=y@net.deal.T,x@net.deal
        m0,m1=normalize(x*mass0),normalize(y*mass1)
        px,py=x.new_zeros(self.call_shape),y.new_zeros(self.call_shape)
        px.reshape(-1,self.h)[self.call_positions]=x
        py.reshape(-1,self.h)[self.call_positions]=y
        sign=1-2*self.a
        c0=sign*(py@self.call_matrices.transpose(1,2)).reshape(-1,self.h)[self.call_positions]/mass0.clamp_min(1e-30)
        c1=-sign*(px@self.call_matrices).reshape(-1,self.h)[self.call_positions]/mass1.clamp_min(1e-30)
        slot=0 if need is None else need
        if self.refresh_now:
            f=net.feature_parts(self.leaf_last,x,y,self.a,m0,m1,c0,c1)
            self.raw_cache[slot].copy_(net.trunk(f))
        # CALL, posterior projection and CF masses are ALWAYS fresh.
        raw=self.raw_cache[slot]+torch.cat((c0,c1),1)
        v0,v1=net.project(raw,m0,m1)
        return v0*(ry@net.deal.T),v1*(rx@net.deal)

    def step(self):
        for seat in (0,1):
            if self.observing:
                q=frontier_queries(self,self.real_rows,self.capture.generator)
                if q is not None:
                    q['query_phase']=torch.full_like(q['last'],seat);self.capture.record(q)
            q0,q1,v=self.backup(None if seat==0 and self.values else seat)
            if seat==0 and self.values:
                for s in (0,1):self.targets[s].add_(self.counter*v[s]/self.root_mass[s])
            if seat==self.a:
                self.reg0.add_(q0-v[seat][:,None]).clamp_min_(0)
                self.p0.copy_(self.normalize(self.reg0,self.legal0,self.uniform0,1))
            else:
                self.reg1.add_(q1-(q1*self.p1).sum(2,keepdim=True)).clamp_min_(0)
                self.p1.copy_(self.normalize(self.reg1,self.legal1,self.uniform1,2))
        self.counter.add_(1);select=self.counter==self.draws
        self.chosen0.copy_(torch.where(select[:,None,None],self.p0,self.chosen0))
        self.chosen1.copy_(torch.where(select[:,None,None,None],self.p1,self.chosen1))

    def advance(self,iteration):
        if iteration in self.capture_times:
            self.refresh_now=True;self.observing=True
            try:self.step()
            finally:self.observing=False
        else:super().advance(iteration)
        self.refresh_now=True

    def run(self,x,y,updates,*args,**kwargs):
        self.real_rows=len(x)
        self.capture_times=(self.capture.schedule(updates,self.refresh_interval)
            if self.capture is not None and self.capture.enabled and self.values else set())
        return super().run(x,y,updates,*args,**kwargs)


class AvgEngine(SeatEngine):
    """Linear CFR-AVG finite differences of *counterfactual* leaf values.

    At depth two each seat acts once, so average strategy is the linear average
    at each infoset (the player's own root reach cancels). Two alternating
    phase histories remain separate. Deployment samples the current profile
    before update t, and passes its matching average-profile beliefs.

    Labels use the final average local policy with fresh average-belief leaves.
    This is an explicit CFR-AVG bootstrap target, not the CFR-D mean gradient.
    Effective finite-difference leaves are NOT clipped to utility bounds.
    """
    def __init__(self,tree,net,batch,values=True,graph=True,refresh=4,capture=None,stable_numerics=False):
        self.stable_numerics=stable_numerics
        self.avg_ready=False;self.phase=0;self.correcting=False
        super().__init__(tree,net,batch,values,False,refresh=refresh,capture=capture)
        self.sums=[[torch.zeros_like(self.p0),torch.zeros_like(self.p1)] for _ in (0,1)]
        self.averages=[[torch.zeros_like(self.p0),torch.zeros_like(self.p1)] for _ in (0,1)]
        self.previous=[[torch.zeros_like(self.raw_cache[0][:,:self.h]) for _ in (0,1)] for _ in (0,1)]
        self.sample_belief=[torch.zeros_like(self.p0),torch.zeros_like(self.p1)]
        self.iterate=[torch.zeros_like(self.p0),torch.zeros_like(self.p1)]
        self.avg_ready=True;self.reset()
        self.refresh_graphs={}
        if graph and tree.device.type=='cuda':
            stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for flag in (True,False):
                    self.refresh_now=flag
                    for _ in range(2):self.step()
            torch.cuda.current_stream().wait_stream(stream)
            for flag in (True,False):
                self.reset();self.refresh_now=flag
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):self.step()
                self.refresh_graphs[flag]=g
            self.reset()

    def reset(self):
        super().reset()
        if self.avg_ready:
            for group in self.sums+self.averages+self.previous:
                for z in group:z.zero_()
            for z in self.sample_belief+self.iterate:z.zero_()
        self.correcting=False

    def leaf_values(self,ranges,need):
        if not self.correcting:return super().leaf_values(ranges,need)
        p0,p1=self.averages[self.phase]
        x,y=(self.x,self.y) if self.a==0 else (self.y,self.x)
        xx=(x[:,None]*p0[:,1:])[:,self.ni].reshape(-1,self.h)
        yy=(y[:,None]*p1[:,self.ni,self.nj]).reshape(-1,self.h)
        raw=(xx,yy) if self.a==0 else (yy,xx)
        # Current refresh cache is indexed by alternating phase.
        value=super().leaf_values(raw,self.phase)
        t=self.counter+1
        result=tuple(linear_cfr_avg_difference(v,old,self.counter,roundoff_zero=True) if self.stable_numerics
            else ((t+1)/2)*v-((t-1)/2)*old for v,old in zip(value,self.previous[self.phase]))
        for old,v in zip(self.previous[self.phase],value):old.copy_(v)
        return result

    def step(self):
        if not self.avg_ready:return
        t=self.counter+1;weight=t*(t+1)/2
        self.iterate[0].copy_(self.p0);self.iterate[1].copy_(self.p1)
        for seat in (0,1):
            self.phase=seat
            for total,avg,p in zip(self.sums[seat],self.averages[seat],(self.p0,self.p1)):
                total.add_(t*p);avg.copy_(total/weight)
            if seat==0:
                chosen=t==self.draws
                for dst,p in zip((self.chosen0,self.chosen1),(self.p0,self.p1)):
                    shape=(len(chosen),)+(1,)*(p.ndim-1)
                    dst.copy_(torch.where(chosen.reshape(shape),p,dst))
                for dst,p in zip(self.sample_belief,self.averages[0]):
                    dst.copy_(torch.where(chosen.reshape((len(chosen),)+(1,)*(p.ndim-1)),p,dst))
            if self.observing:
                q=frontier_queries(self,self.real_rows,self.capture.generator,policies=self.averages[seat])
                if q is not None:
                    q['query_phase']=torch.full_like(q['last'],seat);self.capture.record(q)
            self.correcting=True
            q0,q1,v=self.backup(seat)
            self.correcting=False
            if seat==self.a:
                advantage=(centered_advantages(q0,self.p0,1,self.legal0) if self.stable_numerics else q0-v[seat][:,None])
                self.reg0.add_(advantage).clamp_min_(0)
                self.p0.copy_(self.normalize(self.reg0,self.legal0,self.uniform0,1))
            else:
                advantage=(centered_advantages(q1,self.p1,2,self.legal1) if self.stable_numerics else q1-(q1*self.p1).sum(2,keepdim=True))
                self.reg1.add_(advantage).clamp_min_(0)
                self.p1.copy_(self.normalize(self.reg1,self.legal1,self.uniform1,2))
        self.counter.add_(1)

    @torch.no_grad()
    def run(self,x,y,updates,draws=None,trace=False,trace_draws=None,**kwargs):
        n=len(x);self.x[:n].copy_(x);self.y[:n].copy_(y)
        self.x[n:].copy_(x[-1:]);self.y[n:].copy_(y[-1:])
        self.draws.fill_(updates)
        if draws is not None:self.draws[:n].copy_(draws)
        self.reset();self.real_rows=n
        self.capture_times=self.capture.schedule(updates,self.refresh_interval) if self.capture and self.capture.enabled and self.values else set()
        wanted=None if trace_draws is None else set(trace_draws)
        policies=[];beliefs=[];limit=updates if self.values or trace or draws is None else int(draws.max())
        for it in range(1,limit+1):
            self.advance(it)
            if trace and (wanted is None or it in wanted):
                policies.append(self.pack(*[p[:n] for p in self.iterate]))
                beliefs.append(self.pack(*[p[:n] for p in self.averages[0]]))
        values=(torch.zeros_like(x),torch.zeros_like(y))
        if self.values:
            self.p0.copy_(self.averages[0][0]);self.p1.copy_(self.averages[0][1])
            self.correcting=False;self.refresh_now=True
            _,_,v=self.backup()
            values=tuple(z[:n]/m[:n] for z,m in zip(v,self.root_mass))
        return dict(sampled_policy=self.pack(self.chosen0[:n],self.chosen1[:n]),
            belief_policy=self.pack(*[p[:n] for p in self.sample_belief]),values=values,
            trace=torch.cat(policies) if trace else None,belief_trace=torch.cat(beliefs) if trace else None)


class SeatSearch(BatchedSearch):
    def __init__(self,*args,method='current',refresh=4,capture=None,**kwargs):
        super().__init__(*args,**kwargs)
        self.method=method;self.refresh_interval=refresh;self.capture=capture
        self.engine_type=partial(AvgEngine if method=='average' else SeatEngine,refresh=refresh,capture=capture)

    @torch.no_grad()
    def solve(self,last,actor,x,y,updates,draws=None,values=True,trace=False,**kw):
        if self.method!='average':return super().solve(last,actor,x,y,updates,draws,values,trace,**kw)
        # Preserve the coupled current/average profiles when combining batches.
        tree=self.tree(last,actor);batch=min(self.batch(last,actor),1<<(max(1,len(x))-1).bit_length())
        if self.engines and any(k[:2]!=(last,actor) for k in self.engines):self.clear()
        key=(last,actor,batch,values)
        if key not in self.engines:self.engines[key]=self.engine_type(tree,self.net,batch,values,graph=x.is_cuda)
        engine=self.engines[key];rows=[]
        for begin in range(0,len(x),batch):
            rows.append(engine.run(x[begin:begin+batch],y[begin:begin+batch],updates,
                draws[begin:begin+batch] if draws is not None else None,trace=trace,**kw))
        result={k:torch.cat([z[k] for z in rows]) for k in ('sampled_policy','belief_policy')}
        result['values']=tuple(torch.cat([z['values'][s] for z in rows]) for s in (0,1))
        for k in ('trace','belief_trace'):result[k]=torch.cat([z[k] for z in rows]) if trace else None
        return result
