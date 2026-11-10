"""Vectorised terminal payoffs shared by solvers and traversal backends."""

from __future__ import annotations

import numpy as np

from liars_poker.infoset import NO_CLAIM


def claim_truth_matrices(rules, hand_rank_counts, opponent_hand_rank_counts=None):
    if opponent_hand_rank_counts is None:
        opponent_hand_rank_counts = hand_rank_counts
    matrices = []
    for claim_idx in range(len(rules.claims)):
        truth = np.ones((len(hand_rank_counts), len(opponent_hand_rank_counts)), dtype=bool)
        for rank, need in rules.claim_requirements(claim_idx):
            counts = hand_rank_counts[:, rank]
            truth &= counts[:, None] + opponent_hand_rank_counts[None, :, rank] >= need
        truth &= rules._claim_possible(claim_idx)
        matrices.append(truth)
    return matrices


def exact_truth_matrices(truth_matrices):
    highest = np.full(np.asarray(truth_matrices[0]).shape, NO_CLAIM, dtype=np.int32)
    for claim_idx, truth in enumerate(truth_matrices):
        highest[truth] = claim_idx
    return [highest == claim_idx for claim_idx in range(len(truth_matrices))]


class ExactTerminalPayoffs:
    """Compute the highest true claim once per dealt hand pair, on its device."""

    def __init__(self, rules, device):
        import torch

        requirements = torch.zeros((len(rules.claims), rules.spec.ranks),
                                   dtype=torch.long, device=device)
        for claim_idx in range(len(rules.claims)):
            for rank, count in rules.claim_requirements(claim_idx):
                requirements[claim_idx, rank - 1] = count
        self.requirements = requirements
        self.claim_ids = torch.arange(len(rules.claims), device=device)
        self.possible = torch.tensor([rules._claim_possible(claim_idx)
                                      for claim_idx in range(len(rules.claims))],
                                     device=device, dtype=torch.bool)

    def highest(self, total_counts):
        truth = (total_counts[:, None, :] >= self.requirements[None, :, :]).all(dim=2)
        truth &= self.possible[None, :]
        return self.claim_ids.expand_as(truth).masked_fill(~truth, NO_CLAIM).max(dim=1).values

    @staticmethod
    def values(highest, last_claim, deal_indices, *, actor, traverser):
        wins = highest.index_select(0, deal_indices) == last_claim
        values = wins.float() * 2 - 1
        return values if actor == traverser else -values
