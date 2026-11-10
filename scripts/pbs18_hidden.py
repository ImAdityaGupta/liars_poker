"""Realization-equivalent behavioral policies for private seed mixtures."""
import torch


@torch.no_grad()
def realization_contribution(tree, policy, weight=1.0):
    """Own reach only: each player independently chooses a private policy seed.

    Unit root reach makes the mixture independent of initial hand probabilities.
    Opponent reach MUST NOT enter this posterior over a player's private seed.
    """
    ones=policy.new_ones((len(policy),tree.h))
    reach=tree.reaches(policy,ones,ones)
    own=torch.where(tree.actors[tree.parent][None,:,None]==0,
                    reach[0][:,tree.parent],reach[1][:,tree.parent])
    return weight*own*policy


@torch.no_grad()
def hidden_seed_mixture(tree, policies, weights):
    if len(policies)!=len(weights) or not policies:
        raise ValueError('Supply one nonnegative weight per policy')
    if any(w<0 for w in weights) or sum(weights)<=0:
        raise ValueError('Mixture weights must have positive total mass')
    total=torch.zeros_like(policies[0])
    for policy,weight in zip(policies,weights):
        total.add_(realization_contribution(tree,policy,weight))
    return tree.normalize_strategy(total)
