"""Within-solve neural refresh experiment; never caches reach-weighted CFVs.

Each alternating half-step has its own saved raw conditional predictions.
Current blocker masses and bounded zero-sum projection are recomputed every
half-step. Refresh at iterations 1, 1+R, ...; all actual CFR iterates remain
eligible for the usual linearly weighted private draw.
"""
from functools import partial
import torch
from scripts.pbs18_core import normalize
from scripts.pbs18_value_v2 import valid_range
from scripts.pbs55_bounded_value import BoundedCompactValue, bounded_heads
from scripts.pbs55_mixed_collection import BatchedSearch
from scripts.pbs_two_action import TwoActionEngine


class RefreshEngine(TwoActionEngine):
    def __init__(self, tree, net, batch, values=True, graph=True, refresh=4):
        if refresh < 1 or not isinstance(net, BoundedCompactValue):
            raise ValueError('Positive refresh interval and bounded compact model required')
        self.refresh_interval = refresh
        self.refresh_now = True
        self.raw_cache = None
        super().__init__(tree, net, batch, values, graph=False)
        shape = (len(self.leaf_last), 2*self.h)
        self.raw_cache = [tree.d.new_zeros(shape) for _ in (0, 1)]
        self.refresh_graphs = {}
        if graph and tree.device.type == 'cuda':
            stream = torch.cuda.Stream(); stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for flag in (True, False):
                    self.refresh_now = flag
                    for _ in range(2): self.step()
            torch.cuda.current_stream().wait_stream(stream)
            for flag in (True, False):
                self.refresh_now = flag
                captured = torch.cuda.CUDAGraph()
                with torch.cuda.graph(captured): self.step()
                self.refresh_graphs[flag] = captured
        self.reset()

    def reset(self):
        super().reset()
        self.refresh_now = True
        if self.raw_cache is not None:
            for raw in self.raw_cache: raw.zero_()

    def advance(self, iteration):
        self.refresh_now = (iteration-1) % self.refresh_interval == 0
        if self.refresh_graphs: self.refresh_graphs[self.refresh_now].replay()
        else: self.step()
        # A final value target or standalone diagnostic backup is always fresh.
        self.refresh_now = True

    def leaf_values(self, ranges, need):
        net = self.net
        raw_x, raw_y = ranges
        x, y = valid_range(raw_x), valid_range(raw_y)
        sx, sy = raw_x.sum(-1, keepdim=True), raw_y.sum(-1, keepdim=True)
        if self.a == 1: x, y, sx, sy = y, x, sy, sx
        mass0, mass1 = y@net.deal.T, x@net.deal
        m0, m1 = normalize(x*mass0), normalize(y*mass1)
        slot = 0 if need is None else need
        if self.refresh_now:
            f = torch.cat((torch.nn.functional.one_hot(self.leaf_last+1, net.k+1).to(x.dtype),
                x, y, m0@net.hand_summary, m1@net.hand_summary), 1)
            self.raw_cache[slot].copy_(net.trunk(f))
        raw = self.raw_cache[slot]
        v0, v1 = bounded_heads(raw[:, :self.h], raw[:, self.h:], m0, m1)
        result = (v0*(mass0*sy), v1*(mass1*sx))
        return result if self.a == 0 else result[::-1]


class RefreshSearch(BatchedSearch):
    def __init__(self, *args, refresh=1, **kwargs):
        if refresh < 1: raise ValueError('refresh must be positive')
        super().__init__(*args, **kwargs)
        self.refresh_interval = refresh
        # The control uses exactly the previous production implementation.
        self.engine_type = TwoActionEngine if refresh == 1 else partial(RefreshEngine, refresh=refresh)
