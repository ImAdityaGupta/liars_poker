"""Range-conditioned two-expert leaf contractions, with bounded workspace.

One gate is refreshed at the start of each full alternating CFR iteration;
both player updates use it. Inspection refreshes at the average-policy PBS.
No [frontiers, hands, hands] tensor is ever constructed.
"""
import torch
from scripts.pbs_large_choice import LargeChoiceEngine


class RangeChoiceEngine(LargeChoiceEngine):
    def __init__(self, *args, net, **kwargs):
        super().__init__(*args, net=net, **kwargs)
        self.range_model = net
        self.gates = self.d.new_full((self.batch*len(self.tree.boundary),), .5)
        self.expert_groups = []
        for ids, call, _ in self.choice_leaf.groups:
            claim = int(self.tree.lasts[self.tree.boundary[ids[0] % len(self.tree.boundary)]])
            a, b = net.weighted_experts[claim]
            # Base + gated difference avoids needless cancellation when the
            # experts agree, including the exact static-model endpoint.
            delta=a-b
            self.expert_groups.append((claim, torch.cat((call.T, b.T, delta.T), 1).contiguous(),
                torch.cat((call, b, delta), 0).contiguous()))

    def leaves(self, reaches, seat, *, initial_values=None, best_response=False):
        if not len(self.tree.boundary):return None
        count, h, actor = len(self.tree.boundary), len(self.d), self.tree.actor
        value = self.d.new_empty(self.batch*count, h) if initial_values is None else initial_values
        probability = None if best_response or self.updating else self.choice_average()
        for (ids, _, _), (claim, forward, backward) in zip(self.choice_leaf.groups, self.expert_groups):
            for begin in range(0, len(ids), self.leaf_rows):
                ii = ids[begin:begin+self.leaf_rows]
                nodes, batch = self.tree.boundary[ii % count], ii//count
                own, other = reaches[actor][batch, nodes], reaches[1-actor][batch, nodes]
                if not self.updating or seat == 0:
                    # One public gate, independent of the actual dealt hand.
                    g = self.range_model.gate(claim, own, other)
                    if self.updating:self.gates[ii] = g
                else:g = self.gates[ii]
                if best_response:p = None
                elif probability is not None:p = probability[ii]
                else:
                    reg = self.choice_reg[ii];mass = reg.sum(1, keepdim=True)
                    p = torch.where(mass > 0, reg/mass.clamp_min(1e-30), .5)
                if self.updating and seat == 0:
                    self.choice_sum[ii] = self.choice_sum[ii]+(self.counter+1)*own[:, None]*p
                if seat == actor:
                    qc, qb, qdelta = self.mm(other, forward).split(h, -1)
                    qm = qb+g[:, None]*qdelta
                    out = torch.maximum(qc, qm) if best_response else qc*p[:, 0]+qm*p[:, 1]
                    if self.updating:
                        delta = qm-qc;mean = delta*p[:, 1]
                        advantage = torch.stack((-mean, delta-mean), 1)
                        scale = torch.maximum(qc.abs(), qm.abs())[:, None]
                        advantage = torch.where(advantage.abs() > 8*torch.finfo(value.dtype).eps*scale, advantage, 0.)
                        self.choice_reg[ii] = (self.choice_reg[ii]+advantage).clamp_min(0)
                else:
                    weighted = torch.cat((own*p[:, 0], own*p[:, 1],
                        own*p[:, 1]*g[:, None]), -1)
                    out = -self.mm(weighted, backward)
                if initial_values is None:value[ii] = out
                else:value[batch, nodes] = out
        return value.reshape(self.batch, count, h) if initial_values is None else None

    @torch.no_grad()
    def inspect(self):
        # The inherited inspector's leaf_actions() uses a static matrix.
        # Recompute both profile and BR contractions through the range oracle.
        p=self.average();roots=self.entered(average=True)
        reach=self.reaches(p,*roots);values=[];br=[]
        for seat in (0,1):
            leaf=self.leaves(reach,seat) if len(self.tree.boundary) else None
            values.append(self.backup(p,reach,seat,leaf)[0])
            brleaf=self.leaves(reach,seat,best_response=True) if len(self.tree.boundary) and seat==self.tree.actor else leaf
            br.append(self.backup(p,reach,seat,brleaf,best_response=True)[0])
        return p,reach,values,br


class RangeChoiceSearch:
    """Factory returning the existing later-search recipe with a new engine.

    The override is process-local and scoped to synchronous solve(); no frozen
    production source files are edited or shared worker behavior changed.
    """
    def __new__(cls, *args, **kwargs):
        from scripts import pbs_large_search as module
        class Search(module.LargeChoiceSearch):
            def solve(self, *args, **kwargs):
                old = module.LargeChoiceEngine
                module.LargeChoiceEngine = RangeChoiceEngine
                try:return super().solve(*args, **kwargs)
                finally:module.LargeChoiceEngine = old
        return Search(*args, **kwargs)
