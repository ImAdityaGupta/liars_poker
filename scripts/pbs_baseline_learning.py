"""Half-mixture residual learning with actual-frontier supervision.

No fixed opponent supplies a proposal or a training target. Fully terminal
tails use ordinary CFR+; belief-dependent learned leaves use modified CFR-AVG.
"""
import gc,time
from functools import partial
from math import comb
import torch
from scripts.pbs_broad_avg import BroadSearch,BroadAvgEngine
from scripts.pbs_call_depth import CallTree,LayerCallDepthEngine
from scripts.pbs_simple_leaf_search import SimpleLeafEngine,SimplePersistentLeaf
from scripts.pbs_compact_runtime import SharedMassTree
from scripts.pbs18_block_learning import row
from scripts.pbs_protected_supervision import META


class HalfBroadSearch(BroadSearch):
    def __init__(self,*args,terminal_cutoff=12,teacher=False,batch_tuning=None,**kw):
        super().__init__(*args,stable_numerics=True,**kw)
        self.terminal_cutoff=terminal_cutoff;self.teacher=teacher
        self.batch_tuning=batch_tuning or {}
        self.engine_type=partial(SimpleLeafEngine,mode='learned',refresh=self.refresh_interval,capture=self.capture)

    def terminal(self,last):return last>=0 and self.t.shape[-1]-last-1<=self.terminal_cutoff

    def depth(self,last):
        rem=self.t.shape[-1]-last-1
        if self.terminal(last):return 2*((rem+2)//2)
        return 4 if last<0 or rem<=(28 if self.teacher else 20) else 2

    def budget(self,last,updates):return self.opening_updates if last<0 else updates

    def tree(self,last,actor):
        key=last,actor
        if key not in self.trees:
            cls=CallTree if self.terminal(last) else SharedMassTree
            kw={} if self.terminal(last) else dict(shared_calls=True)
            self.trees[key]=cls(self.d,self.t,last,actor,depth=self.depth(last),**kw)
        return self.trees[key]

    def batch(self,last,actor):
        if last<0:return 1
        if self.terminal(last):return min(128,max(1,200000//self.tree(last,actor).e))
        depth=self.depth(last)
        anchors=sorted((int(k.split(':')[1]),v) for k,v in self.batch_tuning.items() if int(k.split(':')[0])==depth and int(k.split(':')[1])<=last)
        if anchors:return anchors[-1][1]
        if self.depth(last)==2:return super().batch(last,actor)
        rem=self.t.shape[-1]-last-1
        return max(1,min(32,8192//max(comb(rem,4),1)))

    def _engine(self,last,actor,n):
        key=last,actor,n
        if key!=self.deep_key:
            self.clear();tree=self.tree(last,actor)
            if self.terminal(last):self.deep_engine=LayerCallDepthEngine(tree,n,graph=True)
            else:
                self.deep_engine=BroadAvgEngine(tree,self.net,n,self.refresh_interval,
                    graph=last>=0,chunk=2048,stable_numerics=True)
                lasts=tree.lasts[tree.boundary].expand(n,-1).reshape(-1)
                self.deep_engine.leaf=SimplePersistentLeaf(self.net,lasts,(actor+tree.depth)%2,chunk=2048,learned=True)
                self.deep_engine.log_every=16
                self.deep_engine.opening_query_shots=64
            self.deep_key=key
        return self.deep_engine

    @torch.no_grad()
    def solve(self,last,actor,x,y,updates,draws=None,values=True,trace=False,**kw):
        if not self.terminal(last):return super().solve(last,actor,x,y,updates,draws,values,trace,**kw)
        if trace:raise ValueError('Terminal policy traces are intentionally not retained')
        rows=[]
        for begin in range(0,len(x),self.batch(last,actor)):
            end=min(len(x),begin+self.batch(last,actor))
            rows.append(self._engine(last,actor,end-begin).run(x[begin:end],y[begin:end],updates,
                None if draws is None else draws[begin:end],values=values))
        result={k:torch.cat([r[k] for r in rows]) for k in ('sampled_policy','belief_policy')}
        result['values']=tuple(torch.cat([r['values'][s] for r in rows]) for s in (0,1)) if values else (torch.zeros_like(x),torch.zeros_like(y))
        if values:result['gap_percent']=torch.cat([r['gap_percent'].reshape(-1) for r in rows])
        result.update(trace=None,belief_trace=None)
        return result

    def stream_blocks(self,last,actor,x,y,updates,draws,callback):
        for begin in range(0,len(x),self.batch(last,actor)):
            end=min(len(x),begin+self.batch(last,actor))
            solved=self.solve(last,actor,x[begin:end],y[begin:end],updates,draws[begin:end],values=False)
            callback(begin,end,solved['sampled_policy'],solved['belief_policy'])


class HalfQueryTeacher:
    def __init__(self,search,updates=1024,terminal_updates=512):
        self.search=search;self.updates=updates;self.terminal_updates=terminal_updates
    def batch(self,last):return self.search.batch(last,0)
    def clear(self):self.search.clear()
    @torch.no_grad()
    def solve(self,data,ids):
        s=self.search;last=int(data['last'][ids[0]]);actor=int(data['actor'][ids[0]])
        x,y=(data[k][ids].to(s.d.device) for k in ('x','y'));tick=time.perf_counter()
        terminal=s.terminal(last);updates=self.terminal_updates if terminal else self.updates
        result=s.solve(last,actor,x,y,updates,values=True)
        record=row(s.tree(last,actor),x,y,result['values'])
        for k in META:record[k]=data[k][ids].clone()
        record['teacher_kind']=torch.full((len(ids),),0 if terminal else s.depth(last),dtype=torch.long)
        record['teacher_updates']=torch.full((len(ids),),updates,dtype=torch.long)
        record['terminal_gap_percent']=result['gap_percent'].detach().cpu().reshape(-1) if terminal else torch.full((len(ids),),float('nan'))
        assert all(bool(torch.isfinite(record[k]).all()) for k in ('x','y','v0','v1'))
        assert max(float(record[k].abs().max()) for k in ('v0','v1'))<1.002
        if s.d.is_cuda:torch.cuda.synchronize()
        return record,time.perf_counter()-tick
