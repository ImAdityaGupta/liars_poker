"""Short batched local solves estimate frontier-value error for allocation.

The probe is a selection heuristic. It uses the same public PBS/own-hand
information as ordinary search, and every candidate action remains in the
final expanded tree. No scoring joint, fixed-opponent labels, or deeper
reference policy is used to choose branches.
"""
import gc
import time
import torch
from scripts.pbs_dense_collection import DenseDataSearch
from scripts.pbs_simple_leaf_search import SimplePersistentLeaf
from scripts.pbs18_value_v2 import valid_range


class ProbeSearch(DenseDataSearch):
    def depth(self,last):return super().depth(last) if self.terminal(last) else 2


@torch.no_grad()
def probe_frontier_values(tree,policy,x,y,net,updates=32,batch=64,log=None):
    assert len(x)==1
    began=time.perf_counter();actor=(tree.actor+tree.base_depth)%2
    reach=tree.reaches(policy,x,y);ii=tree.boundary
    rx,ry=(r[0,ii] for r in reach);last=tree.lasts[ii]
    baseline=SimplePersistentLeaf(net,last,actor,learned=False)(rx,ry)
    model=ProbeSearch(tree.d,tree.t,net,terminal_cutoff=0,terminal_updates=updates,
        adaptive=False,batches=(batch,batch,batch))
    values=[torch.empty_like(rx),torch.empty_like(ry)]
    for claim in last.unique().tolist():
        ids=torch.where(last==claim)[0]
        for part in ids.split(batch):
            a,b=valid_range(rx[part]),valid_range(ry[part])
            result=model.solve(claim,actor,a,b,updates,values=True)
            values[0][part]=result['values'][0]*(ry[part]@tree.d.T)
            values[1][part]=result['values'][1]*(rx[part]@tree.d)
        model.clear();gc.collect()
        if x.is_cuda:torch.cuda.empty_cache()
        if log:log(kind='frontier_probe',last=claim,rows=len(ids),updates=updates,
            seconds=time.perf_counter()-began)
    mass=(x*(y@tree.d.T)).sum()
    errors=[(a-b).abs() for a,b in zip(values,baseline)]
    joint=((rx*errors[0]).sum(1)+(ry*errors[1]).sum(1))/mass
    cf=((x*errors[0]).sum(1)+(y*errors[1]).sum(1))/mass
    return dict(probe=joint[None],probe_cf=cf[None],seconds=time.perf_counter()-began,
        values=values,baseline=baseline)
