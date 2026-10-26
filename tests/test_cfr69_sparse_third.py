"""Sparse third-decision lookup and whole-game/leaf-policy consistency."""
from __future__ import annotations

from itertools import combinations
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout
from scripts.cfr69_continuation_service import suffix_payoff
from scripts.cfr69_sparse_third import (
    DenseFirstResponseOverlay, SparseThirdDecisionOverlay, empty_overlay,
    public_rank,
)
from scripts.run_cfr69_guarded_first_response import OverlayResponder
from scripts.run_cfr69_sparse_suffix_cycle import root_artifact, root_priority
from liars_poker.core import GameSpec
from liars_poker.policies.neural import NeuralPolicy


class DeterministicModel(torch.nn.Module):
    def __init__(self, actor: int):
        super().__init__()
        self.actor = actor

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        history = features[:, -5:]
        logits = torch.full((len(features), 6), -torch.inf)
        if self.actor == 0:
            # P1 raises to claim 2 at its first response, then calls claim 3.
            action = torch.where(history[:, 3] > 0, 0, 3)
        else:
            # P2 raises to 1, raises to 3, then calls a claim of 4.
            action = torch.where(history[:, 4] > 0, 0,
                                 torch.where(history[:, 2] > 0, 4, 2))
        logits.scatter_(1, action[:, None], 0.0)
        return logits


def tiny_engine():
    engine = BatchedOpeningRollout.__new__(BatchedOpeningRollout)
    engine.device = torch.device("cpu")
    engine.n_claims = 5
    engine.claim_indices = torch.arange(5)
    engine.hand_features = torch.zeros((2, 1))
    engine.model = (DeterministicModel(0), DeterministicModel(1))
    engine.truth = torch.zeros((5, 2, 2), dtype=torch.bool)
    engine.responder = None
    engine.p1_third_overlay = None
    engine.p1_first_overlay = None
    return engine


def test_public_ranks_and_illegal_saved_actions():
    roots = np.asarray(list(combinations(range(7), 4)), dtype=np.int16)
    assert np.array_equal(np.sort(public_rank(roots, 7)), np.arange(len(roots)))
    bad = np.zeros((1, 2, 6), np.float32)
    bad[:, :, 2] = 1.0  # Claim 1 is illegal after claim 3.
    try:
        SparseThirdDecisionOverlay(np.array([[0, 1, 2, 3]]), bad,
                                   claim_count=5, hand_count=2)
    except ValueError:
        pass
    else:
        raise AssertionError("Illegal third-decision row was accepted")


def test_sparse_rows_match_whole_game_and_continuation_and_fallback(tmp_path):
    roots = np.asarray([[0, 1, 2, 3]], dtype=np.int16)
    rows = np.zeros((1, 2, 6), dtype=np.float32)
    rows[0, 0, 5] = 1.0  # Hand 0 raises to claim 4.
    rows[0, 1, 0] = 1.0  # Hand 1 calls.
    overlay = SparseThirdDecisionOverlay(roots, rows, claim_count=5,
                                         hand_count=2)
    overlay.save(tmp_path)
    loaded = SparseThirdDecisionOverlay.load(tmp_path, claim_count=5,
                                              hand_count=2)
    assert set(loaded.as_responder_rows()) == {15}
    engine = tiny_engine()
    h0 = np.asarray([0, 1], dtype=np.int64)
    h1 = np.asarray([1, 0], dtype=np.int64)
    opening = np.zeros(2, dtype=np.int64)
    draws = np.zeros((2, 5), dtype=np.float32)
    baseline = engine.run(h0, h1, opening, draws)
    np.testing.assert_array_equal(baseline, [1.0, 1.0])
    reached = {}
    modified = engine.run(h0, h1, opening, draws,
                          p1_third_overlay=loaded, third_root_mass=reached)
    np.testing.assert_array_equal(modified, [-1.0, 1.0])
    assert reached == {(0, 1, 2, 3): 2.0}
    engine.p1_third_overlay = loaded
    suffix = suffix_payoff(engine, np.asarray([[0, 1, 2], [0, 1, 2]]),
                           h0, h1, draws)
    np.testing.assert_array_equal(suffix, modified)
    empty = empty_overlay(5, 2)
    np.testing.assert_array_equal(engine.run(h0, h1, opening, draws,
                                             p1_third_overlay=empty), baseline)


def test_dense_first_response_uses_public_root_and_p1_hand():
    table = np.zeros((10, 2, 6), dtype=np.float32)
    table[:, :, 0] = 1
    table[0, 0, 0] = 0
    table[0, 0, 3] = 1  # (0,1), hand 0 raises to claim 2.
    first = DenseFirstResponseOverlay(table, claim_count=5, hand_count=2)
    history = torch.zeros((3, 5))
    history[0, [0, 1]] = 1
    history[1, [0, 1]] = 1
    history[2, [1, 2]] = 1
    result = first.apply(history, torch.tensor([0, 1, 0]))
    np.testing.assert_array_equal(result[:, 0].numpy(), [0, 1, 1])
    assert result[0, 3] == 1
    assert len(first.as_responder_rows()) == 10


def test_fresh_responder_reads_the_same_saved_third_rows():
    spec = GameSpec(ranks=3, suits=2, hand_size=1,
                    claim_kinds=("RankHigh", "Pair"), suit_symmetry=True)
    policy = NeuralPolicy(spec, hidden_sizes=(8, 8))
    probe = OverlayResponder(policy, None, {})
    n, k = probe.n, probe.k
    saved = np.zeros((1, n, k + 1), dtype=np.float32)
    saved[0, :, 0] = 1
    overlay = SparseThirdDecisionOverlay(np.array([[0, 1, 2, 3]]), saved,
                                         claim_count=k, hand_count=n)
    br = OverlayResponder(policy, None, overlay.as_responder_rows())
    np.testing.assert_array_equal(br._probs(15), saved[0])
    br._fetch([15])  # Batch fetch must not overwrite a saved policy row.
    np.testing.assert_array_equal(br._probs(15), saved[0])


def test_new_responder_game_roots_enter_next_sparse_batch():
    discovery = {"results": {
        "B": {"roots": [{"history": [0, 1, 2, 3], "mass": .02}]},
        "D1": {"roots": [{"history": [1, 2, 3, 4], "mass": .04},
                           {"history": [0, 1, 2, 3], "mass": .01},
                           {"history": [1, 2, 3, 68], "mass": .9}]}}}
    selected = root_priority(discovery, {(0, 1, 2, 3)}, set(),
                             limit=2, refresh=1)
    assert selected == [(1, 2, 3, 4), (0, 1, 2, 3)]


def test_cycle_retry_preserves_incomplete_root_artifact(tmp_path):
    first = tmp_path / "root_0_1_2_3"
    first.mkdir()
    (first / "progress.jsonl").write_text("partial", encoding="utf-8")
    retry = root_artifact(tmp_path, "0_1_2_3")
    assert retry == tmp_path / "root_0_1_2_3_retry01"
    retry.mkdir()
    (retry / "summary.json").write_text("{}", encoding="utf-8")
    assert root_artifact(tmp_path, "0_1_2_3") == retry
    assert (first / "progress.jsonl").read_text(encoding="utf-8") == "partial"


if __name__ == "__main__":
    test_public_ranks_and_illegal_saved_actions()
    test_dense_first_response_uses_public_root_and_p1_hand()
    test_fresh_responder_reads_the_same_saved_third_rows()
    test_new_responder_game_roots_enter_next_sparse_batch()
    with tempfile.TemporaryDirectory() as path:
        test_cycle_retry_preserves_incomplete_root_artifact(Path(path))
    with tempfile.TemporaryDirectory() as path:
        test_sparse_rows_match_whole_game_and_continuation_and_fallback(Path(path))
