"""Exact compact-policy evaluation/derivatives from a supplied public belief.

The joint initial belief includes chance/blockers once. Occupancy updates in
this restricted policy class are a local optimizer, not an exact Nash solver.
"""
import torch
from scripts.pbs_last_claim_game import LastClaimGame


class RangeLastClaimGame(LastClaimGame):
    def __init__(self, deal, truth, joint, *, last, actor):
        super().__init__(deal, truth)
        assert -1 <= last < self.k and actor in (0, 1)
        assert joint.shape == deal.shape and joint.device == deal.device
        assert torch.isfinite(joint).all() and (joint >= 0).all() and joint.sum() > 0
        assert not (joint[deal == 0] != 0).any()
        self.initial_joint = joint / joint.sum()
        self.initial_state, self.initial_actor = last + 1, actor

    def derivatives(self, policy, values=None):
        v = self.evaluate(policy) if values is None else values
        reach = torch.zeros_like(v)
        reach[self.initial_actor, self.initial_state] = self.initial_joint
        grad = torch.zeros_like(policy)
        for state in range(self.initial_state, self.k + 1):
            if state:
                grad[0, state, :, 0] = (reach[0, state] * self.call[state-1]).sum(1)
                grad[1, state, :, 0] = (reach[1, state] * self.call[state-1]).sum(0)
            if state < self.k:
                grad[0, state, :, state+1:] = torch.einsum('ij,aij->ia', reach[0, state], v[1, state+1:])
                grad[1, state, :, state+1:] = -torch.einsum('ij,aij->ja', reach[1, state], v[0, state+1:])
                reach[1, state+1:] += policy[0, state, :, state+1:].T[:, :, None] * reach[0, state][None]
                reach[0, state+1:] += policy[1, state, :, state+1:].T[:, None, :] * reach[1, state][None]
        masses = torch.stack((reach[0].sum(2), reach[1].sum(1)))
        return grad, masses, reach

    def diagnostics(self, policy):
        """Exact values and best single-public-node deviations, NOT full BRs."""
        v = self.evaluate(policy)
        grad, mass, reach = self.derivatives(policy, v)
        legal_grad = grad.masked_fill(~self.legal[None, :, None], -torch.inf)
        # A deviation may change every own-hand row at one public node.
        gain = (legal_grad.max(-1).values - (grad * policy).sum(-1)).sum(-1)
        terminal = (mass[:, 1:] * policy[:, 1:, :, 0]).sum()
        return dict(p1_utility=float((v[self.initial_actor, self.initial_state] * self.initial_joint).sum()),
                    best_one_node_gain_win_pp=(50 * gain.max(-1).values).tolist(),
                    terminal_probability=float(terminal),
                    probability_error=float((policy.sum(-1)-1).abs().max()),
                    max_abs_value=float(v.abs().max()))
