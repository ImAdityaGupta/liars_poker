"""Hand-independent minimum-raise prefix, then the existing actual-policy D1.

The prefix length counts the attacker's own decisions, including P1's opening.
History alone determines the prefix; no hidden defender state is available.
"""
import torch
from scripts.pbs_sog_stable_d1 import StableActualD1


class MinRaiseD1:
    def __init__(self, target, turns, base=None):
        if not isinstance(turns, int) or turns < 0:
            raise ValueError('turns must be a nonnegative integer')
        self.turns = turns
        self.base = base if base is not None else StableActualD1(target)
        self.seat = 1-target.seat
        self.d, self.k = target.search.d, target.search.t.shape[-1]

    def forced(self, history):
        return int(history).bit_count()//2 < self.turns

    @torch.no_grad()
    def tensor_probabilities(self, histories, actor):
        assert actor == self.seat
        hs = list(map(int, histories))
        assert all(h.bit_count()%2 == actor for h in hs)
        out = self.d.new_zeros(len(hs), len(self.d), self.k+1)
        free = []
        for i, h in enumerate(hs):
            assert h >= 0 and h.bit_length() <= self.k
            if self.forced(h):
                # Action 0 = CALL; claim j uses action column j+1.
                action = h.bit_length()+1 if h.bit_length() < self.k else 0
                out[i, :, action] = 1
            else:
                free.append(i)
        if free:
            out[free] = self.base.tensor_probabilities([hs[i] for i in free], actor)
        return out


def path_details(actions, defender, opening, turns):
    """Played paths only: exclude D1's hypothetical sibling queries."""
    history = 0
    outside = 0
    forced_raises = 0
    forced_calls = 0
    for ply, action in enumerate(actions):
        actor = ply % 2
        if actor == defender:
            outside += int(not opening.covers(history))
        elif ply//2 < turns:
            forced_raises += int(action > 0)
            forced_calls += int(action == 0)
        if action == 0:
            break
        history |= 1 << (action-1)
    return dict(outside_opening=outside > 0, outside_opening_decisions=outside,
                forced_raises=forced_raises, forced_calls=forced_calls,
                prefix_completed=forced_raises >= turns)
