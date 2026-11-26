"""Modified CFR-AVG with fresh baseline contractions and flexible residual heads."""
from functools import partial
import torch
from scripts.pbs_seat_search import AvgEngine,SeatSearch
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs18_core import normalize
from scripts.pbs_cfr_avg_numerics import linear_cfr_avg_difference


class RepresentationEngine(AvgEngine):
    def __init__(self,tree,net,batch,values=True,graph=True,refresh=4,capture=None,stable_numerics=False):
        super().__init__(tree,net,batch,values,False,refresh,capture,stable_numerics)
        self.raw_cache=[tree.d.new_zeros((len(self.leaf_last),net.raw_width)) for _ in (0,1)]
        if len(self.leaf_last):
            self.baseline_matrices=(net.baseline_payoff[self.a,tree.last+3:tree.k]
                if net.baseline_kind=='policy' else (1-2*self.a)*self.call_matrices)
        self.refresh_graphs={}
        if graph and tree.device.type=='cuda':
            stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for flag in (True,False):
                    self.refresh_now=flag
                    for _ in range(2):self.step()
            torch.cuda.current_stream().wait_stream(stream)
            for flag in (True,False):
                self.reset();self.refresh_now=flag;g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):self.step()
                self.refresh_graphs[flag]=g
            self.reset()

    def direct_values(self,ranges,need):
        net=self.net;rx,ry=ranges;x,y=valid_range(rx),valid_range(ry)
        mass0,mass1=y@net.deal.T,x@net.deal
        m0,m1=normalize(x*mass0),normalize(y*mass1)
        px,py=x.new_zeros(self.call_shape),y.new_zeros(self.call_shape)
        px.reshape(-1,self.h)[self.call_positions]=x
        py.reshape(-1,self.h)[self.call_positions]=y
        c0=(py@self.baseline_matrices.transpose(1,2)).reshape(-1,self.h)[self.call_positions]/mass0.clamp_min(1e-30)
        c1=-(px@self.baseline_matrices).reshape(-1,self.h)[self.call_positions]/mass1.clamp_min(1e-30)
        slot=0 if need is None else need
        if self.refresh_now:
            exact_call=None
            if net.extra_call:
                sign=1-2*self.a
                exact_call=(sign*(py@self.call_matrices.transpose(1,2)).reshape(-1,self.h)[self.call_positions]/mass0.clamp_min(1e-30),
                    -sign*(px@self.call_matrices).reshape(-1,self.h)[self.call_positions]/mass1.clamp_min(1e-30))
            f=net.feature_parts(self.leaf_last,x,y,self.a,m0,m1,c0,c1,exact_call=exact_call)
            self.raw_cache[slot].copy_(net.trunk(f))
        v0,v1=net.compose(self.raw_cache[slot],c0,c1,m0,m1)
        return v0*(ry@net.deal.T),v1*(rx@net.deal)

    def leaf_values(self,ranges,need):
        if not self.correcting:return self.direct_values(ranges,need)
        p0,p1=self.averages[self.phase]
        x,y=(self.x,self.y) if self.a==0 else (self.y,self.x)
        xx=(x[:,None]*p0[:,1:])[:,self.ni].reshape(-1,self.h)
        yy=(y[:,None]*p1[:,self.ni,self.nj]).reshape(-1,self.h)
        raw=(xx,yy) if self.a==0 else (yy,xx)
        value=self.direct_values(raw,self.phase);t=self.counter+1
        result=tuple(linear_cfr_avg_difference(v,old,self.counter,roundoff_zero=True) if self.stable_numerics
            else ((t+1)/2)*v-((t-1)/2)*old for v,old in zip(value,self.previous[self.phase]))
        for old,v in zip(self.previous[self.phase],value):old.copy_(v)
        return result


class RepresentationSearch(SeatSearch):
    def __init__(self,*args,refresh=4,capture=None,stable_numerics=False,**kw):
        self.stable_numerics=stable_numerics
        super().__init__(*args,method='average',refresh=refresh,capture=capture,**kw)
        self.engine_type=partial(RepresentationEngine,refresh=refresh,capture=capture,stable_numerics=stable_numerics)
