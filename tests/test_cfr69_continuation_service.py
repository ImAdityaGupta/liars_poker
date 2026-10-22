"""Small checks for public-history suffix values and lazy caching."""
from __future__ import annotations

import numpy as np
import torch
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.cfr69_continuation_service import (
    ContinuationValueService, ValueRequest, suffix_payoff,
)


class FixedModel(torch.nn.Module):
    def __init__(self, actor: int):
        super().__init__()
        self.actor = actor

    def forward(self, features):
        logits = torch.full((len(features), 5), -torch.inf)
        logits[:, 0 if self.actor == 0 else 4] = 0.0
        return logits


class TinyEngine:
    def __init__(self):
        self.device = torch.device("cpu")
        self.n_claims = 4
        self.claim_indices = torch.arange(4)
        self.hand_features = torch.zeros((2, 1))
        self.model = (FixedModel(0), FixedModel(1))
        self.truth = torch.zeros((4, 2, 2), dtype=torch.bool)
        self.truth[3, 0, 1] = True


def test_suffix_follows_public_history_and_payoff_sign():
    engine = TinyEngine()
    history = np.asarray([[0], [0]], dtype=np.int64)
    h0 = np.asarray([0, 1])
    h1 = np.asarray([1, 0])
    draws = np.zeros((2, 4), dtype=np.float32)
    # P2 raises to claim 3 and P1 calls. A true P2 claim loses for P1.
    np.testing.assert_array_equal(
        suffix_payoff(engine, history, h0, h1, draws), [-1.0, 1.0])


def test_service_deduplicates_and_handles_final_claim_exactly():
    service = ContinuationValueService({"B": TinyEngine()}, reps=2,
                                        batch_size=4, seed=3,
                                        max_cache_entries=1)
    query = ValueRequest((0,), 0, 1, "B")
    means, se = service.evaluate([query, query])
    np.testing.assert_array_equal(means, [-1.0, -1.0])
    np.testing.assert_array_equal(se, [0.0, 0.0])
    assert service.unique_rollout_queries == 1
    assert service.rollout_rows == 2
    assert service.evaluate([query])[0][0] == -1.0
    assert service.cache_hits == 2
    final = ValueRequest((3,), 0, 1, "B")
    assert service.evaluate([final])[0][0] == 1.0
    assert service.rollout_rows == 2
    # A request is returned even if a later batch evicts it from the cache.
    np.testing.assert_array_equal(service.evaluate([query, final])[0],
                                  [-1.0, 1.0])


def test_dense_path_matches_sparse_values_and_avoids_cache():
    sparse = ContinuationValueService({"B": TinyEngine()}, reps=2,
                                       batch_size=4, seed=11)
    dense = ContinuationValueService({"B": TinyEngine()}, reps=2,
                                      batch_size=4, seed=11)
    requests = [ValueRequest((0,), 0, 1, "B"),
                ValueRequest((0,), 1, 0, "B")]
    expected, _ = sparse.evaluate(requests)
    actual, _ = dense.evaluate_dense((0,), np.array([0, 1]),
                                      np.array([1, 0]), "B")
    np.testing.assert_array_equal(actual, expected)
    assert len(dense.cache) == 0


def test_generated_responder_only_controls_first_p2_continuation():
    class ClaimModel(torch.nn.Module):
        def __init__(self, claim):
            super().__init__()
            self.claim = claim

        def forward(self, features):
            logits = torch.full((len(features), 7), -torch.inf)
            logits[:, self.claim + 1] = 0.0
            return logits

    class ResponderEngine:
        device = torch.device("cpu")
        n_claims = 6
        claim_indices = torch.arange(6)
        hand_features = torch.zeros((2, 1))
        model = (ClaimModel(2), ClaimModel(5))
        truth = torch.zeros((6, 2, 2), dtype=torch.bool)
        responder = object()

        def _response_actions(self, history, last, hand, depth):
            return torch.full_like(last, 1 if depth == 1 else -1)

    engine = ResponderEngine()
    history = np.array([[0]], dtype=np.int64)
    h0 = np.array([0])
    h1 = np.array([1])
    draws = np.zeros((1, 6), dtype=np.float32)
    engine.responder_first_only = True
    # P2 raises to 1, P1 raises to 2, then B raises to 5; P1 calls false.
    np.testing.assert_array_equal(suffix_payoff(engine, history, h0, h1, draws), [1.0])
    engine.responder_first_only = False
    # With full replanning, P2 instead calls P1's false claim of 2.
    np.testing.assert_array_equal(suffix_payoff(engine, history, h0, h1, draws), [-1.0])


if __name__ == "__main__":
    test_suffix_follows_public_history_and_payoff_sign()
    test_service_deduplicates_and_handles_final_claim_exactly()
    test_dense_path_matches_sparse_values_and_avoids_cache()
    test_generated_responder_only_controls_first_p2_continuation()
