import tempfile
import unittest
from pathlib import Path

import numpy as np

from liars_poker.core import GameSpec, possible_starting_hands
from liars_poker.env import rules_for_spec
from liars_poker.policies.neural import NeuralPolicy
from liars_poker.serialization import save_policy
from scripts.benchmark_cfr69_first_response_leaves import run_prefix
from scripts.run_cfr69_start_depth3_pilot import (
    SampledStartCFRPlus, rollout_three_claim_prefix,
)


class StartDepthThreePilotTests(unittest.TestCase):
    def test_variable_prefix_matches_existing_fixed_prefix_rollout(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            spec = GameSpec(ranks=3, suits=2, hand_size=1,
                            claim_kinds=("RankHigh", "Pair"), suit_symmetry=True)
            save_policy(NeuralPolicy(spec, hidden_sizes=(8, 8)), str(path / "b"))
            opening = np.zeros((len(tuple(possible_starting_hands(spec))),
                                len(rules_for_spec(spec).claims)), dtype=np.float32)
            opening[:, 0] = 1.0
            np.save(path / "opening.npy", opening)
            solver = SampledStartCFRPlus(
                path / "b", path / "b", path / "opening.npy",
                device="cpu", reps=2, batch_size=32, seed=11)
            rng = np.random.default_rng(7)
            pairs = solver.pairs[rng.choice(len(solver.pairs), size=12)]
            h0 = pairs[:, 0].astype(np.uint8)
            h1 = pairs[:, 1].astype(np.uint8)
            claims = np.tile(np.array([0, 1, 2], dtype=np.uint8), (12, 1))
            uniforms = rng.random((12, solver.k), dtype=np.float32)
            engine = solver.leaves.engines["B"]
            actual = rollout_three_claim_prefix(engine, h0, h1, claims, uniforms)
            expected = run_prefix(engine, h0, h1, 0, 1, claims[:, 2], uniforms)
            np.testing.assert_allclose(actual, expected, atol=1e-6)
            solver.run(2, 2, path / "metrics.jsonl")
            self.assertGreater(solver.leaves.requested, 0)
            self.assertTrue((path / "metrics.jsonl").exists())
            self.assertTrue((path / "policy_0002" / "response_hids.json").exists())
            score = solver.evaluate_fixed(32, batch_size=16)
            self.assertTrue(np.isfinite(score["B"]["candidate_p1_win"]))


if __name__ == "__main__":
    unittest.main()
