"""Fresh-belief mixed compact continuations for each independent frontier."""
import torch
from scripts.pbs_last_claim_fast import FastRangeGames, StableRangeLearner
from scripts.pbs_sog_range_continuation import RangeContinuationService


class IterativeWorkspace:
    def __init__(self, d, t, reference, batch, start, graph=True, updates=128, pair_tile=32,
                 skip_unreachable_prefix=False):
        # Claims below the starting bucket can never be legal again. Remove
        # their state AND action axes, rather than processing zero-filled rows
        # on every iteration. Local state 1 is original state `start`.
        self.offset = start-1
        columns = torch.cat((torch.zeros(1, dtype=torch.long, device=d.device),
                             torch.arange(start, t.shape[-1]+1, device=d.device)))
        compact = reference[:, start-1:, :, columns].contiguous()
        compact[:, 0].zero_(); compact[:, 0, :, 1:] = 1/(len(columns)-1)
        game_class = FastRangeGames
        if skip_unreachable_prefix:
            from scripts.pbs_last_claim_live_suffix import LiveSuffixRangeGames
            game_class = LiveSuffixRangeGames
        self.game = game_class(d, t[..., start-1:].contiguous(), batch, start_state=1,
                               initial_policy=compact, pair_tile=pair_tile)
        self.learner = StableRangeLearner(self.game)
        self.raw_x = d.new_ones(batch, len(d)); self.raw_y = torch.ones_like(self.raw_x)
        self.output = d.new_empty(batch, len(d), len(d)); self.updates = updates
        self.begin_graph = self.end_graph = None
        if graph and d.is_cuda:
            self.learner.compile()
            self.begin(); self.end(); torch.cuda.synchronize()
            self.begin_graph = torch.cuda.CUDAGraph(); self.end_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.begin_graph): self.begin()
            with torch.cuda.graph(self.end_graph): self.end()
        self.begin()

    def begin(self):
        self.game.copy_joint(self.raw_x, self.raw_y)
        self.learner.reset()

    def end(self):
        self.output.copy_(self.learner.matrices())

    def run(self, states, actor, x, y):
        self.game.states.copy_(states-self.offset); self.game.actors.fill_(actor)
        self.raw_x.copy_(x); self.raw_y.copy_(y)
        if self.begin_graph: self.begin_graph.replay()
        else: self.begin()
        self.learner.advance(self.updates)
        if self.end_graph: self.end_graph.replay()
        else: self.end()
        return self.output


class IterativeRangeContinuationService(RangeContinuationService):
    def __init__(self, *args, updates=128, pair_tile=32, skip_unreachable_prefix=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.updates, self.pair_tile = updates, pair_tile
        self.skip_unreachable_prefix = skip_unreachable_prefix

    def make_workspace(self, start):
        return IterativeWorkspace(self.d, self.t, self.reference, self.batch, start,
                                  self.graph, self.updates, self.pair_tile,
                                  skip_unreachable_prefix=self.skip_unreachable_prefix)

    def fill(self, *args, **kwargs):
        result = super().fill(*args, **kwargs)
        result.pop('passes', None)
        result.update(inner_updates=self.updates, pair_tile=self.pair_tile,
                      belief_rule='fresh_exact_occupancy_each_inner_update',
                      average='linear_joint_occupancy', tie_tolerance=2e-6, prior_weight=1e-3,
                      skip_unreachable_prefix=self.skip_unreachable_prefix)
        return result
