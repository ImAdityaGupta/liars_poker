"""Reuse topology, graph captures and GPU arenas across independent replays."""
from collections import Counter
import torch
from scripts.pbs_stream_engine import Arena,StreamEngine
from scripts.pbs_stream_overlay import OverlayBuffers,OverlayParent


class ReplayWorkspace:
    def __init__(self,d,truth,net,plans,*,growth=(),averages=True,leaf_rows=16384,fast_cf=False):
        self.d,self.truth,self.net=d,truth,net
        self.fast_cf=fast_cf
        self.arena=Arena(plans,len(d),device=d.device,averages=averages,leaf_rows=leaf_rows)
        counts=Counter(v['plan'] for g in growth for v in g['expansions'])
        self.overlay_buffers=OverlayBuffers(max(counts.values()),len(d),d.device) if counts else None
        self.engines={};self.active=None
        self.child_arena=None;self.child_engines={}

    def engine(self,plan):
        key=(plan['second'],plan['batch'])
        if self.overlay_buffers is not None:self.overlay_buffers.count.zero_()
        if key not in self.engines:
            if self.overlay_buffers is None:e=StreamEngine(self.arena,self.d,self.truth,self.net,*key)
            else:e=OverlayParent(self.arena,self.d,self.truth,self.net,*key,overlay_buffers=self.overlay_buffers)
            e.fast_cf=self.fast_cf
            e.compile_halves();self.engines[key]=e;self.active=e
        e=self.engines[key]
        if self.active is not e:e.activate();self.active=e
        e.clear_state()
        return e
