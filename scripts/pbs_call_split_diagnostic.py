"""Opt-in diagnostic: difference only the learned residual, back up CALL directly.

This is algebraically the same linear CFR-AVG correction: CALL counterfactual
values are linear in the opponent realization plan. It is not a new baseline
or a change to the network. No production search factory selects these classes.
"""
import torch
from scripts.pbs_broad_avg import BroadAvgEngine
from scripts.pbs_representation_runtime import RepresentationEngine
from scripts.pbs_cfr_avg_numerics import linear_cfr_avg_difference


def residual_difference(value, call, previous, counter):
    residual=value-call
    tolerance=8*torch.finfo(value.dtype).eps*(value.abs()+call.abs())
    residual=torch.where(residual.abs()>tolerance,residual,0.)
    result=linear_cfr_avg_difference(residual,previous,counter,roundoff_zero=True)
    previous.copy_(residual)
    return result


class CallSplitBroad(BroadAvgEngine):
    def exact_call(self,x,y):
        c0,c1=torch.empty_like(x),torch.empty_like(y)
        sign=1-2*self.leaf.actor
        for ids,u in self.leaf.groups:
            c0[ids]=sign*(y[ids]@u.T)
            c1[ids]=-sign*(x[ids]@u)
        return c0,c1

    def counterfactual(self,last,x,y,actor):
        if not self.correcting:return super().counterfactual(last,x,y,actor)
        values=self.leaf(x,y,self.phase,self.fresh)
        average_call=self.exact_call(x,y)
        r=self.tree.reaches(self.p,self.x,self.y)
        current=[v[:,self.tree.boundary].reshape(-1,self.tree.h) for v in r]
        current_call=self.exact_call(*current)
        result=list(values);seat=self.phase
        previous=self.previous[seat]
        effective=residual_difference(values[seat].reshape_as(previous),
            average_call[seat].reshape_as(previous),previous,self.counter)
        result[seat]=effective.reshape_as(values[seat])+current_call[seat]
        return tuple(result)


class CallSplitCompact(RepresentationEngine):
    def exact_call(self,raw):
        rx,ry=raw
        px,py=rx.new_zeros(self.call_shape),ry.new_zeros(self.call_shape)
        px.reshape(-1,self.h)[self.call_positions]=rx
        py.reshape(-1,self.h)[self.call_positions]=ry
        sign=1-2*self.a
        return (sign*(py@self.call_matrices.transpose(1,2)).reshape(-1,self.h)[self.call_positions],
                -sign*(px@self.call_matrices).reshape(-1,self.h)[self.call_positions])

    def leaf_values(self,ranges,need):
        if not self.correcting:return self.direct_values(ranges,need)
        p0,p1=self.averages[self.phase]
        x,y=(self.x,self.y) if self.a==0 else (self.y,self.x)
        xx=(x[:,None]*p0[:,1:])[:,self.ni].reshape(-1,self.h)
        yy=(y[:,None]*p1[:,self.ni,self.nj]).reshape(-1,self.h)
        average=(xx,yy) if self.a==0 else (yy,xx)
        values=self.direct_values(average,self.phase)
        average_call=self.exact_call(average);current_call=self.exact_call(ranges)
        return tuple(residual_difference(v,c,old,self.counter)+cur
            for v,c,old,cur in zip(values,average_call,self.previous[self.phase],current_call))
