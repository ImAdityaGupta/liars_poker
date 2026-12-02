"""Composite replay graphs for a fixed parent/growth stage.

All historical upper policies and counter values remain inputs. Graphs are
retired at a growth/kernel transition; no graph survives a topology change.
Only GPU-resident child state is eligible. The normal replay remains fallback.
"""
import time
import torch
from scripts.pbs_partition_replay import PartitionReplay
from scripts.pbs_gpu_state import state_arrays


class GraphPartitionReplay(PartitionReplay):
    def __init__(self,*args,**kwargs):
        kwargs['compact_batches']=True
        kwargs['packed_children']=True
        super().__init__(*args,**kwargs)
        from scripts.pbs_resident_children import ResidentChildren
        self.eligible=(not self.averages and (self.overlay is None or isinstance(self.overlay.store,ResidentChildren)))
        if self.overlay is not None and self.overlay.arena is not None:
            self.overlay.arena.pin_metadata=True
        if self.early is not None:
            from scripts.pbs_early_average import EarlyAverages
            self.early=EarlyAverages([self.plan],len(self.d),self.truth.shape[-1],self.d.device,resident=True)
        self.staged=[torch.empty_like(z[0]) for z in self.traces]
        self.step=torch.zeros((),device=self.d.device)
        self.graph=None;self.signature=None;self.ready=False
        self.graph_builds=0;self.graph_steps=0
        # One small readback per partition, instead of synchronizing twice on
        # every update. Child support is handled on device inside the graph.
        self.support=[]
        for seat in (0,1):
            z=self.traces[2] if seat==0 else self.traces[1]
            self.support.append(torch.any(z*self.priors[1-seat]!=0,dim=(-2,-1)).cpu().tolist())

    def _operation(self,t,average,enabled):
        old,new,other=self.staged
        if self.overlay is not None:
            self.overlay.active=None
        for seat,first in ((0,old),(1,new)):
            if not enabled[seat]:continue
            own=[first,other];roots=[p*r for p,r in zip(own,self.priors)]
            if self.overlay is not None:
                self.overlay.prepare(self.index,self.parent,seat,own,self.priors,self.step,
                                     global_iteration=t,average=average)
            self.parent.counter.copy_(self.step)
            self.parent.average_counter.copy_(self.step) if average else self.parent.average_counter.fill_(-1)
            self.parent.half_pass(seat,roots,own)
            if self.quant:
                for name,z in state_arrays(self.parent):
                    if name in (f'reg{seat}','choice' if seat==0 else 'response'):
                        self.quant[name].roundtrip(z,self.parent.counter)
                self.parent.normalize(self.parent.reg[seat],seat,out=self.parent.p[seat])

    @torch.no_grad()
    def advance(self,count=None):
        if not self.eligible:return super().advance(count)
        stop=self.total if count is None else min(self.total,self.completed+count)
        start=time.perf_counter();last=start
        for t in range(self.completed,stop):
            stable=self.child_kernels[t]=='fixed_tf32x3_v1'
            active=0
            if self.overlay is not None:
                self.overlay.stable_math=stable;self.overlay.private_graphs=stable
                self.overlay.graph_children=True;self.overlay.replay_inline=True
                self.overlay.max_graph_shapes=128
                active=sum(g['activate_iteration']<=t for g in self.overlay.groups[self.index])
            average=t>=self.average_start;counter=int(self.counters[t])
            enabled=tuple(s[t] for s in self.support)
            signature=(stable,active,average,enabled)
            if signature!=self.signature:
                self.graph=None;self.ready=False;self.signature=signature
            for dst,z in zip(self.staged,self.traces):dst.copy_(z[t])
            self.step.fill_(counter)
            if average and self.early is not None:
                self.early.record(0,self.parent,[self.staged[0],self.staged[2]],counter)
            if not self.ready:
                # This is a real iteration, not an extra warmup update.
                self._operation(t,average,enabled);self.ready=True
            else:
                if self.graph is None:
                    self.graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(self.graph):self._operation(t,average,enabled)
                    self.graph_builds+=1
                self.graph.replay();self.graph_steps+=1
            self.completed=t+1
            if self.progress and time.perf_counter()-last>15:
                last=time.perf_counter();self.progress(stage='partition_replay',partition=self.index,
                    update=self.completed,updates=self.total,seconds=last-start,
                    graph_builds=self.graph_builds,graph_steps=self.graph_steps)
        return self
