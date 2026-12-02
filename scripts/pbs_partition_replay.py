"""Reconstruct a single parent and its growing children from trunk policies.

Only this parent's final averages are accumulated. Child averages are held in
a losslessly compressed temporary store, so a concentrated expansion need not
fit in VRAM. No upper decision is recomputed during replay.
"""
import time
import torch
from scripts.pbs_stream_engine import Arena,StreamEngine
from scripts.pbs_stream_overlay import OverlayManager,OverlayParent
from scripts.pbs_gpu_state import GPUStateCodec,RegretStore,AverageStore,state_arrays
from scripts.pbs_regret_codec import make_codec


class PartitionReplay:
    def __init__(self,d,truth,net,plan,index,traces,priors,*,precision='f32',algorithm='ANS',
                 growth=(),counters=None,average_start=0,averages=True,leaf_rows=16384,progress=None,workspace=None,
                 collect_early=False,resident_children=True,quant_codec=None,child_kernels=None,compact_batches=False,
                 resident_reserve_bytes=6*2**30,packed_children=False):
        self.d,self.truth,self.net=d,truth,net
        self.plan,self.index=plan,index;self.priors=priors;self.precision=precision
        self.traces=[z.to(d.device) for z in traces]
        self.total=len(traces[0]);self.counters=list(range(self.total)) if counters is None else list(counters)
        self.average_start=average_start;self.progress=progress;self.completed=0
        self.child_kernels=['legacy']*self.total if child_kernels is None else child_kernels
        if len(self.child_kernels)!=self.total or any(k not in ('legacy','fixed_tf32x3_v1') for k in self.child_kernels):
            raise ValueError('Invalid child numerical-kernel history')
        self.averages=averages
        from scripts.pbs_early_average import EarlyAverages
        self.early=EarlyAverages([plan],len(d),truth.shape[-1],d.device) if collect_early else None
        self.arena=workspace.arena if workspace else Arena([plan],len(d),device=d.device,leaf_rows=leaf_rows,averages=averages)
        relevant=[dict(iteration=g['iteration'],expansions=[v for v in g['expansions'] if v['plan']==index]) for g in growth]
        self.overlay=None
        if any(g['expansions'] for g in relevant):
            codec=GPUStateCodec(algorithm,precision,hands=len(d));store=RegretStore(codec,max_bytes=64*2**30)
            avg=AverageStore(algorithm,max_bytes=96*2**30) if averages else None
            self.overlay=OverlayManager(d,truth,net,[plan],[],store,max_batch=128,target_nodes=200000,
                                        leaf_rows=leaf_rows,average_store=avg,
                                        arena=workspace.child_arena if workspace else None,
                                        engines=workspace.child_engines if workspace else None)
            # Fixed contractions reduce each row in the same order regardless
            # of batch size. Replay has far fewer real children than a live
            # global batch; do not pad a one-row group all the way to128.
            self.overlay.compact_replay_batches=compact_batches
            if workspace:workspace.child_arena=self.overlay.arena
            for gi,g in enumerate(relevant):
                self.overlay.generation=gi
                self.overlay.extend(g['expansions'],activate_iteration=g['iteration'])
        if workspace:
            self.parent=workspace.engine(plan)
            if self.overlay is not None:
                if workspace.overlay_buffers is None:raise ValueError('Replay workspace lacks growth buffers')
                self.overlay.buffers=workspace.overlay_buffers
        else:
            if self.overlay is not None:
                self.parent=OverlayParent(self.arena,d,truth,net,plan['second'],plan['batch'],overlay_buffers=self.overlay.buffers)
            else:self.parent=StreamEngine(self.arena,d,truth,net,plan['second'],plan['batch'])
            self.parent.compile_halves()
        if quant_codec is not None and quant_codec.share_quant and precision!='f32':
            name,z=max(state_arrays(self.parent),key=lambda item:item[1].numel())
            quant_codec.half(z,name)
        self.quant={name:(quant_codec.half(z,name) if quant_codec is not None else make_codec(z,precision,291129+i*131))
                    for i,(name,z) in enumerate(state_arrays(self.parent))} if precision!='f32' else {}
        if resident_children and self.overlay is not None:
            need=sum(g['batch']*(sum(g['edges'])+5*g['leaves'])*len(d)*4 for g in self.overlay.groups[index])
            factor=2 if averages else 1
            packed=packed_children and precision=='fixed12' and not averages
            estimate=(int(need*.38)+len(self.overlay.groups[index])*4096) if packed else need*factor
            # Reserve space for lazy graph/leaf/codec workspaces, and never
            # assume every selected subtree is evenly spread over parents.
            reusable=torch.cuda.memory_reserved()-torch.cuda.memory_allocated()
            budget=min(3*2**30,max(0,torch.cuda.mem_get_info()[0]+reusable-resident_reserve_bytes))
            if estimate<=budget:
                from scripts.pbs_resident_children import ResidentChildren,ResidentAverages
                if packed:
                    from scripts.pbs_packed_resident_children import PackedResidentChildren
                    self.overlay.store=PackedResidentChildren(codec,max_bytes=estimate)
                else:self.overlay.store=ResidentChildren(codec,max_bytes=need)
                if averages:self.overlay.average_store=ResidentAverages(max_bytes=need)
            if progress:progress(stage='replay_child_storage',partition=index,resident=estimate<=budget,packed=packed,
                need_gib=estimate/2**30,budget_gib=budget/2**30)

    @torch.no_grad()
    def advance(self,count=None):
        stop=self.total if count is None else min(self.total,self.completed+count)
        start=time.perf_counter();last=start
        for t in range(self.completed,stop):
            if self.overlay is not None:
                self.overlay.stable_math=self.child_kernels[t]=='fixed_tf32x3_v1'
                self.overlay.private_graphs=self.overlay.stable_math
                if self.overlay.stable_math:self.overlay.max_graph_shapes=64
            old,new,other=[z[t] for z in self.traces]
            counter=int(self.counters[t]);average=t>=self.average_start
            for seat,first in ((0,old),(1,new)):
                own=[first,other];roots=[p*r for p,r in zip(own,self.priors)]
                if seat==0 and average and self.early is not None:self.early.record(0,self.parent,own,counter)
                # Recovery needs no averaging work. With identically zero
                # opponent CF reach the whole half-pass is exactly unchanged.
                # Played-policy replay still accumulates own-reach averages.
                if not self.averages and not bool(torch.any(roots[1-seat])):continue
                if self.overlay is not None:
                    self.overlay.prepare(self.index,self.parent,seat,own,self.priors,counter,
                                         global_iteration=t,average=average)
                self.parent.run_half(seat,roots,own,counter,average=average)
                if self.quant:
                    for name,z in state_arrays(self.parent):
                        if name in (f'reg{seat}','choice' if seat==0 else 'response'):
                            self.quant[name].roundtrip(z,self.parent.counter)
                    self.parent.normalize(self.parent.reg[seat],seat,out=self.parent.p[seat])
            self.completed=t+1
            if self.progress and time.perf_counter()-last>15:
                last=time.perf_counter();self.progress(stage='partition_replay',partition=self.index,
                    update=self.completed,updates=self.total,seconds=last-start)
        return self
