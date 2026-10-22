"""Audit saved B/J labels against exact terminal payoffs and a second rollout."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout
from scripts.cfr69_continuation_service import suffix_payoff
from scripts.run_cfr69_start_depth3_pilot import rollout_three_claim_prefix


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.directory / "manifest.json").read_text())
    states = np.load(args.directory / "states.npz")
    h0, h1, claims = (states[key] for key in ("h0", "h1", "claims"))
    labels = [np.load(args.directory / f"labels_{i}.npy") for i in (0, 1)]
    torch.set_num_threads(1)
    engines = [
        BatchedOpeningRollout(manifest["blueprint"], "cpu"),
        BatchedOpeningRollout(manifest["blueprint"], "cpu",
                              opponent=manifest["j_policy"]),
    ]
    truth = engines[0].truth.cpu().numpy()
    actual_truth = truth[claims[:, 2], h0, h1]
    if not np.array_equal(actual_truth, states["latest_truth"]):
        raise AssertionError("Stored latest-claim truth disagrees with game engine")
    root = states["group_root"]
    expected_call = np.where(
        truth[root[:, 1], states["group_h0"], states["group_h1"]], -1, 1)
    if not np.array_equal(expected_call, states["call_p1_payoff"]):
        raise AssertionError("Stored P1 call payoff has wrong sign")

    final = claims[:, 2] == engines[0].n_claims - 1
    terminal = np.where(actual_truth[final], 1.0, -1.0)
    for label in labels:
        if not np.allclose(label[final], terminal[:, None], atol=1e-6):
            raise AssertionError("Final-claim label disagrees with forced P2 call")

    rng = np.random.default_rng(20261022)
    chosen = []
    for source in (0, 1, 2):
        for lo, hi in ((0, 20), (20, 40), (40, 60), (60, 68)):
            pool = np.flatnonzero((states["source"] == source)
                                      & (claims[:, 2] >= lo)
                                      & (claims[:, 2] < hi))
            chosen.extend(rng.choice(pool, size=min(4, len(pool)), replace=False))
    chosen = np.asarray(chosen, dtype=np.int64)
    draws = rng.random((len(chosen), engines[0].n_claims), dtype=np.float32)
    discrepancies = []
    for engine in engines:
        primary = rollout_three_claim_prefix(engine, h0[chosen], h1[chosen],
                                             claims[chosen], draws)
        independent = suffix_payoff(engine, claims[chosen], h0[chosen],
                                    h1[chosen], draws)
        error = np.abs(primary - independent)
        discrepancies.append(float(error.max(initial=0)))
        if not np.allclose(primary, independent, atol=1e-5):
            raise AssertionError("Continuation implementations disagree")
    print(json.dumps({"states_checked_for_truth": len(h0),
                      "sibling_groups_checked_for_call": len(root),
                      "final_claim_labels_checked": int(final.sum()),
                      "nonterminal_states_crosschecked": len(chosen),
                      "max_abs_rollout_disagreement_B_J": discrepancies}, indent=2))


if __name__ == "__main__":
    main()
