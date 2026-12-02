"""Global alternating CFR+ over a two-ply trunk and streamed four-ply suffixes."""
import time
import torch
from scripts.pbs_stream_engine import Arena,StreamEngine,partition_batches
from scripts.pbs_partition_reference import HalfPassEngine
from scripts.pbs_large_tree import LargeTree
from scripts.pbs_gpu_state import GPUStateCodec,RegretStore


class StreamingOpening:
    def __init__(self,d,truth,net,x,y,*,target_nodes=900000,max_batch=32,
                 precision='f32',algorithm='LZ4',leaf_rows=16384,game_matmul_config=None,
                 max_host_gib=130,progress=None,trace_writer=None,expansions=(),lazy_arena=False,host_mode='staged',prefetch=False,
                 early_average=False,raw_children=False,fast_storage=False,fast_children=False,fast_readonly=False,raw_child_limit=1048576,async_d2h=False,pinned_averages=False,
                 fast_paths=False,child_pages=False,resident_averages=False,async_slots=1,graph_children=False,fused_pack=False,
                 fused_normalize=False,fast_cf=False,global_children=False,stable_children=False,merge_children=False,paired_state=False,predecode=False,fast_calls=False):
        self.d,self.truth,self.net,self.roots=d,truth,net,[x,y]
        assert len(x)==len(y)==1
        self.progress=progress;self.iteration=0;self.stage_start=0;self.trace=[];self.trace_writer=trace_writer
        self.online_average=None
        self.plans=partition_batches(truth.shape[-1],target_nodes,max_batch)
        from scripts.pbs_early_average import EarlyAverages
        self.early=EarlyAverages(self.plans,len(d),truth.shape[-1],d.device,pinned=pinned_averages,resident=resident_averages) if early_average else None
        self.arena=None if lazy_arena else Arena(self.plans,len(d),leaf_rows=leaf_rows,pin_metadata=fast_storage)
        self.engines={};self.active=None
        self.codec=GPUStateCodec(algorithm,precision,hands=len(d),host_mode=host_mode)
        self.store=RegretStore(self.codec,int(max_host_gib*2**30),raw_children=raw_children,raw_limit=raw_child_limit)
        if async_d2h and not fast_storage:raise ValueError('Async D2H requires the reusable storage workspace')
        self.store.async_parents=async_d2h
        self.codec.async_slots=async_slots
        self.codec.fused_pack=fused_pack
        self.codec.fused_normalize=fused_normalize
        self.fast_cf=fast_cf
        self.fast_calls=fast_calls
        if global_children and (not fast_storage or precision!='fixed12'):
            raise ValueError('Global children requires exact split12 path caching')
        self.global_batch=global_children;self.global_manager=None
        if merge_children and not (global_children and stable_children):raise ValueError('Merged arithmetic requires reproducible child kernels')
        self.stable_children=stable_children;self.merge_children=merge_children
        if predecode and (not prefetch or not fast_storage or algorithm!='ANS' or paired_state):
            raise ValueError('Predecode requires the validated ANS/split12 parent prefetch path')
        if prefetch:
            self.store.enable_prefetch();self.store.prefetcher.predecode=predecode
        self.top=HalfPassEngine(LargeTree(truth.shape[-1],-1,0,d.device,2,[]),d,truth,net=net,graph=False)
        self.top.compile(x,y)
        locations={self.top.tree.masks[node]:i for i,node in enumerate(self.top.tree.boundary.cpu().tolist())}
        for plan in self.plans:
            plan['positions']=torch.tensor([locations[h] for h in plan['histories']],device=d.device,dtype=torch.int64)
        self.config=game_matmul_config
        self.fast_storage,self.fast_children,self.fast_readonly=fast_storage,fast_children,fast_readonly
        self.fast_paths,self.child_pages=fast_paths,child_pages
        self.graph_children=graph_children
        if fast_storage:
            self.codec.split12=True;self.codec.reuse_output=True;self.codec.share_quant=True
        if paired_state:
            from scripts.pbs_paired_state import PairedState
            self.store.pair_backend=PairedState(self.store)
        self.precision=precision
        self.leaf_rows=leaf_rows
        self.overlay=None
        if expansions:
            from scripts.pbs_stream_overlay import OverlayManager
            self.overlay=OverlayManager(d,truth,net,self.plans,expansions,self.store,
                                        leaf_rows=leaf_rows,game_matmul_config=game_matmul_config)
            self.configure_overlay()

    def configure_overlay(self):
        if self.overlay is not None:
            self.overlay.bulk_support=self.fast_children
            self.overlay.fence_per_bundle=not self.fast_children
            self.overlay.fast_readonly=self.fast_readonly
            self.overlay.fast_paths=self.fast_paths
            self.overlay.coalesced_children=self.child_pages
            self.overlay.graph_children=self.graph_children
            self.overlay.fast_cf=self.fast_cf
            self.overlay.stable_math=self.stable_children
            self.overlay.private_graphs=self.stable_children
            if self.stable_children:self.overlay.max_graph_shapes=64
            self.overlay.pin_metadata=self.fast_storage
            if self.overlay.arena is not None:self.overlay.arena.pin_metadata=self.fast_storage

    def engine(self,plan):
        if self.arena is None:self.arena=Arena(self.plans,len(self.d),leaf_rows=self.leaf_rows,pin_metadata=self.fast_storage)
        key=(plan['second'],plan['batch'])
        if key not in self.engines:
            start=time.perf_counter()
            if self.overlay is None:
                e=StreamEngine(self.arena,self.d,self.truth,self.net,*key,game_matmul_config=self.config)
            else:
                from scripts.pbs_stream_overlay import OverlayParent
                e=OverlayParent(self.arena,self.d,self.truth,self.net,*key,game_matmul_config=self.config,
                                overlay_buffers=self.overlay.buffers)
            e.fast_readonly=self.fast_readonly
            e.fast_cf=self.fast_cf
            if self.fast_calls:
                from scripts.pbs_fast_call_backup import enable
                enable(e)
            e.compile_halves();self.engines[key]=e;self.active=e
            if self.progress:self.progress(stage='stream_compile',second=key[0],batch=key[1],
                seconds=time.perf_counter()-start,templates=len(self.engines),arena_gib=self.arena.bytes/2**30)
        e=self.engines[key]
        if self.active is not e:e.activate();self.active=e
        return e

    @torch.no_grad()
    def advance(self,count,*,record=True):
        for _ in range(count):
            begun=time.perf_counter();row=[];last_event=begun
            avg=self.online_average
            average_iteration=self.iteration-(avg.start if avg is not None else self.stage_start)
            if avg is not None:self.top.average_counter.fill_(average_iteration)
            if self.global_batch and self.overlay is not None and self.global_manager is None:
                if self.store.prefetcher is not None:self.store.prefetcher.clear()
                from scripts.pbs_global_children import GlobalChildren
                self.global_manager=GlobalChildren(self);self.overlay.global_children=self.global_manager
            for seat in (0,1):
                if record:row.append([p.cpu().clone() for p in self.top.p])
                reach=self.top.reaches(self.top.p,*self.top.ones)
                prefix=[r[:,self.top.tree.boundary].clone() for r in reach]
                values=self.d.new_zeros(1,len(self.top.tree.boundary),len(self.d))
                if self.global_manager is not None:
                    self.global_manager.prepare(seat,prefix,self.roots,self.iteration-self.stage_start)
                # Determine exact CF-zero skips once, so every speculative DMA
                # is consumed, including when some prefixes have zero reach.
                active=[];inactive=[]
                for i,plan in enumerate(self.plans):
                    ii=plan['positions'];own=[p[:,ii].squeeze(0) for p in prefix]
                    roots=[p*r for p,r in zip(own,self.roots)]
                    if bool(torch.any(roots[1-seat])):active.append((i,plan,own,roots))
                    elif seat==0 and (self.early is not None or avg is not None):inactive.append((i,plan,own))
                if active:self.store.prefetch(active[0][0])
                for ai,(i,plan,own,roots) in enumerate(active):
                    ii=plan['positions']
                    e=self.engine(plan)
                    self.store.load(i,e)
                    if seat==0 and self.early is not None:self.early.record(i,e,own,average_iteration)
                    if seat==0 and avg is not None:avg.record(i,e,own,self.roots,self.iteration)
                    if ai+1<len(active):self.store.prefetch(active[ai+1][0])
                    if self.overlay is not None:
                        self.overlay.prepare(i,e,seat,own,self.roots,self.iteration-self.stage_start)
                    out=e.run_half(seat,roots,own,self.iteration-self.stage_start)
                    values[:,ii]=out[None]
                    self.store.save_half(i,e,seat,defer_sync=self.fast_storage)
                    if self.progress and time.perf_counter()-last_event>15:
                        last_event=time.perf_counter()
                        self.progress(stage='stream_half_pass',update=self.iteration,seat=seat,
                            batch=i+1,batches=len(self.plans),state_gib=self.store.bytes/2**30,
                            seconds=time.perf_counter()-begun)
                # Zero opponent CF reach permits skipping regrets, but not
                # the protected player's own-reach-weighted policy average.
                for i,plan,own in inactive:
                    e=self.engine(plan)
                    if avg is not None:
                        self.store.load(i,e)
                        avg.record(i,e,own,self.roots,self.iteration)
                        if self.early is not None:self.early.record(i,e,own,average_iteration)
                    else:
                        self.codec.load(self.store.frames.get(i,{}).get('reg0'),e.reg[0],'reg0')
                        e.normalize(e.reg[0],0,out=e.p[0])
                        self.early.record(i,e,own,average_iteration,seats=(0,))
                self.top.half_pass(seat,self.roots,self.top.ones,frontier_values=values)
            self.top.counter.add_(1);self.iteration+=1
            if avg is not None:avg.finish(self.iteration)
            if record:
                if self.trace_writer is None:self.trace.append(row)
                else:
                    k=self.truth.shape[-1]
                    self.trace_writer.append([row[0][0][0,:k].numpy(),row[0][1][0].numpy(),row[1][0][0,:k].numpy()],
                                             self.top,metadata=dict(iteration=self.iteration,stage_start=self.stage_start,
                                                 child_kernel='fixed_tf32x3_v1' if self.stable_children else 'legacy',
                                                 average_start=avg.start if avg is not None else self.stage_start))
            if self.progress:self.progress(stage='stream_update',update=self.iteration,
                seconds=time.perf_counter()-begun,state_gib=self.store.bytes/2**30)

    def start_online_average(self,*,chunk=16*2**20,max_gib=60,algorithm='BITMAP'):
        """Begin a common fresh average without touching regret state or clocks."""
        if self.online_average is not None:raise ValueError('Online averaging is already active')
        from scripts.pbs_online_average import OnlineAverage
        self.online_average=OnlineAverage(self.iteration,chunk=chunk,max_gib=max_gib,algorithm=algorithm)
        for z in [*self.top.sums,*self.top.value_sum]:z.zero_()
        self.top.average_counter=self.top.counter.new_zeros(())
        if self.early is not None:self.early.reset()

    def load_part(self,index):
        plan=self.plans[index];e=self.engine(plan);self.store.load(index,e)
        return e

    def release_gpu(self):
        """Leave host regrets intact while replay/selection uses the GPU."""
        torch.cuda.synchronize()
        self.store.quantized_observer=None;self.global_manager=None
        if self.overlay is not None:self.overlay.global_children=None
        for e in self.engines.values():e.graphs.clear()
        self.engines.clear();self.active=None;self.arena=None
        self.codec.buffers.clear();self.codec.load_gpu=None
        self.codec.encode_output=None;self.codec.packed_buffer=None
        self.codec.async_ring.clear();self.codec.async_next=0;self.codec.save_done=None
        if self.store.pair_backend is not None:
            self.store.pair_backend.buffer=None
            c=self.store.pair_backend.codec
            c.encode_output=None;c.load_gpu=None;c.f32_output=None
            c.async_ring.clear();c.async_next=0;c.save_done=None
        if self.store.prefetcher is not None:self.store.prefetcher.clear()
        if self.overlay is not None:self.overlay.release_gpu()

    @torch.no_grad()
    def grow(self,expansions):
        """Keep compatible regrets and restart the played-policy average."""
        if not expansions:return
        if self.online_average is not None:raise ValueError('Freeze topology while full online averaging is active')
        # A direct restart may be immediately followed by a saved growth
        # commit. Its cached path layout then belongs to the older topology.
        # Rebuild it from the restored regrets, rather than reusing wrong rows.
        self._restored_child_prob=None
        self.store.quantized_observer=None;self.global_manager=None
        if self.overlay is not None:self.overlay.global_children=None
        # Read-only selection uses a synchronous compressed transfer buffer.
        # Training prefetch has its own storage; do not retain both large
        # buffers across growth, especially alongside the child arena.
        if self.store.prefetcher is not None:self.store.prefetcher.clear()
        self.codec.load_gpu=None
        from scripts.pbs_stream_overlay import OverlayManager
        old_buffers=self.overlay.buffers if self.overlay is not None else None
        if self.overlay is None:
            self.overlay=OverlayManager(self.d,self.truth,self.net,self.plans,expansions,self.store,
                                        leaf_rows=self.leaf_rows,game_matmul_config=self.config)
        else:self.overlay.extend(expansions)
        self.configure_overlay()
        # Parent topology and pointer addresses remain unchanged while the
        # overlay fits its spare capacity. Retain those captured graphs.
        if old_buffers is not self.overlay.buffers:
            for e in self.engines.values():e.graphs.clear()
            self.engines.clear();self.active=None
            # Retiring the last graph can retire its pool too.
            if self.arena is not None:self.arena.pool=torch.cuda.graph_pool_handle()
        self.stage_start=self.iteration;self.top.counter.zero_()
        for z in [*self.top.sums,*self.top.value_sum]:z.zero_()
        if self.early is not None:self.early.reset()
        if self.trace_writer is not None:self.trace_writer.commit_growth(self.iteration,expansions)
