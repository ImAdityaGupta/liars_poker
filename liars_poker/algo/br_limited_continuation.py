from __future__ import annotations

from collections import OrderedDict

import numpy as np
import torch

from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.infoset import CALL
from liars_poker.policies.action_conditioned import ActionConditionedQPolicy


class ContinuationValueBatchedBestResponse(BatchedLimitedBestResponse):
    """Depth-limited response search with a fitted-return continuation leaf."""

    def __init__(self, opponent, continuation: ActionConditionedQPolicy,
                 depth: int = 2, epsilon: float = 1e-4, **kwargs):
        opponent.spec.require_symmetric_hands("Continuation-value batched search")
        if opponent.spec.allow_exact:
            raise NotImplementedError("Exact is not yet supported by continuation-value search")
        if continuation.spec != opponent.spec:
            raise ValueError("Continuation and opponent game specs differ")
        super().__init__(opponent, depth=depth, epsilon=epsilon, **kwargs)
        self.continuation = continuation
        self._leaf_values: OrderedDict[tuple[int, int, int], float] = OrderedDict()

    def _cache_leaf_values(self, histories: list[int], hand: int, seat: int) -> None:
        keys = [(history, hand, seat) for history in dict.fromkeys(histories)]
        missing = [key for key in keys if key not in self._leaf_values]
        if not missing:
            return

        own_hand = self.hands[hand]
        features = np.stack([
            self.continuation.encoder.encode(
                own_hand,
                tuple(index for index in range(self.k) if (history >> index) & 1),
            )
            for history, _, _ in missing
        ])
        model = self.continuation._model(seat)
        with torch.inference_mode():
            state = torch.as_tensor(features, device=self.continuation.device)
            q_values = model.score_all_cached(state).float().cpu().numpy()

        conditional_values = []
        for row, (history, _, _) in enumerate(missing):
            legal = self._actions(history)
            columns = [0 if action == CALL else action + 1 for action in legal]
            q_win_probability = float(np.clip(
                (float(np.max(q_values[row, columns])) + 1.0) * 0.5,
                0.0,
                1.0,
            ))
            reach = self._reach(history, seat)
            belief_mass = self.blockers[hand] * reach
            total_mass = float(belief_mass.sum())
            if total_mass <= 0.0:
                call_win_probability = 0.0
            else:
                call_win_probability = self._win(
                    history, hand, seat, seat, reach
                ) / total_mass
            conditional_values.append(max(call_win_probability, q_win_probability))

        for key, value in zip(missing, conditional_values):
            self._leaf_values[key] = value
        while len(self._leaf_values) > 300_000:
            self._leaf_values.popitem(last=False)

    def _leaf_value(self, history: int, hand: int, seat: int) -> float:
        key = (history, hand, seat)
        value = self._leaf_values.get(key)
        if value is None:
            self._cache_leaf_values([history], hand, seat)
            value = self._leaf_values[key]
        else:
            self._leaf_values.move_to_end(key)
        return value

    def _prefetch(self, hid: int, hand: int, seat: int) -> None:
        responder = [(hid, self.depth)]
        leaf_histories: list[int] = []
        while responder:
            opponent_nodes = []
            for history, remaining_depth in responder:
                for action in self._actions(history):
                    if action != CALL:
                        opponent_nodes.append((history | (1 << action),
                                               remaining_depth))
            self._fetch([history for history, _ in opponent_nodes])
            next_responder = {}
            for opponent_history, remaining_depth in opponent_nodes:
                reach = self._reach(opponent_history, seat)
                probabilities = self._probs(opponent_history)
                baseline_mass = float(np.dot(self.blockers[hand], reach))
                for reply in self._actions(opponent_history):
                    if reply == CALL:
                        continue
                    reply_mass = float(np.dot(
                        self.blockers[hand],
                        reach * probabilities[:, reply + 1],
                    ))
                    if reply_mass <= 0.0:
                        continue
                    if (baseline_mass > 0.0 and
                            reply_mass < self.epsilon * baseline_mass):
                        continue
                    child = opponent_history | (1 << reply)
                    if remaining_depth <= 1:
                        leaf_histories.append(child)
                    else:
                        next_responder[child] = remaining_depth - 1
            responder = list(next_responder.items())
        self._cache_leaf_values(leaf_histories, hand, seat)

    def _next_opponent(self, hid: int, hand: int, seat: int,
                       depth: int, *, planning: bool) -> float:
        if not planning or depth > 1:
            return super()._next_opponent(
                hid, hand, seat, depth, planning=planning
            )

        reach = self._reach(hid, seat)
        probabilities = self._probs(hid)
        actions = self._actions(hid)
        columns = np.fromiter(
            (0 if action == CALL else action + 1 for action in actions),
            dtype=np.int64,
            count=len(actions),
        )
        weighted_belief = self.blockers[hand] * reach
        baseline_mass = float(weighted_belief.sum())
        masses = weighted_belief @ probabilities[:, columns]
        alive = masses > 0.0
        call_columns = columns == 0
        pruned = alive & ~call_columns & (baseline_mass > 0.0) & (
            masses < self.epsilon * baseline_mass
        )
        keep = alive & ~pruned
        self.search_branches += int(alive.sum())
        self.skipped_search_branches += int(pruned.sum())
        total = 0.0
        if call_columns.any() and keep[call_columns].any():
            last = self._last_claim(hid)
            total += float((weighted_belief * probabilities[:, 0]) @
                           self._true[hand][:, last])
        for index, action in enumerate(actions):
            if action == CALL or not keep[index]:
                continue
            child = hid | (1 << action)
            total += float(masses[index]) * self._leaf_value(child, hand, seat)
        return total

    def _plan_uncached(self, hid: int, hand: int, seat: int, depth: int) -> float:
        if depth != 1:
            return super()._plan_uncached(hid, hand, seat, depth)

        self.plan_nodes += 1
        reach = self._reach(hid, seat)
        weighted_belief = self.blockers[hand] * reach
        actions = self._actions(hid)
        best = -1.0
        claims = [action for action in actions if action != CALL]
        if CALL in actions:
            best = float(weighted_belief @
                         self._not_true[hand][:, self._last_claim(hid)])
        if not claims:
            return best

        claim_ids = np.asarray(claims, dtype=np.int64)
        reply_histories = [hid | (1 << claim) for claim in claims]
        probabilities = np.stack([self._probs(history) for history in reply_histories])
        legal = np.zeros((len(claims), self.k + 1), dtype=bool)
        legal[:, 0] = True
        legal[:, 1:] = np.arange(self.k)[None, :] > claim_ids[:, None]
        masses = np.einsum("n,mnc->mc", weighted_belief, probabilities)
        baseline_mass = float(weighted_belief.sum())
        alive = (masses > 0.0) & legal
        pruned = alive & (baseline_mass > 0.0) & (
            masses < self.epsilon * baseline_mass
        )
        pruned[:, 0] = False
        keep = alive & ~pruned
        self.search_branches += int(alive.sum())
        self.skipped_search_branches += int(pruned.sum())

        call_value = np.einsum(
            "n,mn,nm->m",
            weighted_belief,
            probabilities[:, :, 0],
            self._true[hand][:, claim_ids],
        )
        leaf_histories = [
            reply_histories[row] | (1 << int(claim_id))
            for row, claim_id in zip(*np.nonzero(keep[:, 1:]))
        ]
        self._cache_leaf_values(leaf_histories, hand, seat)
        continuation = np.zeros_like(masses)
        for row in range(len(claims)):
            for column in np.flatnonzero(keep[row, 1:]):
                claim_id = int(column)
                child = reply_histories[row] | (1 << claim_id)
                continuation[row, claim_id + 1] = self._leaf_value(
                    child, hand, seat
                )
        values = np.where(keep[:, 0], call_value, 0.0) + (
            masses[:, 1:] * continuation[:, 1:]
        ).sum(axis=1)
        return max(best, float(values.max()))
