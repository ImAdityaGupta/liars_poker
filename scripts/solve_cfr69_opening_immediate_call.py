"""Extend the opening opponent menu with an exact immediate-CALL response."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.serialization import load_policy
from scripts.run_cfr69_late_resolve_pilot import deal_distribution
from scripts.solve_cfr69_opening_game import objective, solve


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    policy, spec = load_policy(str(args.base))
    solver = BatchedLimitedBestResponse(policy, depth=1)
    pairs, probability = deal_distribution(spec, solver.hands)
    chance = np.zeros((solver.n, solver.n), dtype=np.float64)
    chance[pairs[:, 0], pairs[:, 1]] = probability
    previous = np.load(args.policies)
    blueprint = np.asarray(previous["B"], dtype=np.float64)
    preliminary = np.asarray(previous["M2000"], dtype=np.float64)
    values = np.asarray(np.load(args.model / "predicted_values.npy"), dtype=np.float64)
    if values.shape != (solver.k, solver.n, solver.n, 3):
        raise ValueError(f"Unexpected value-table shape: {values.shape}")
    # After an immediate opponent CALL, candidate P0 wins iff its opening is true.
    call = np.stack([2.0 * np.asarray(truth, dtype=np.float64) - 1.0
                     for truth in solver.truth], axis=0)
    values = np.concatenate((values, call[..., None]), axis=3)
    # Diagnose where an opponent observing the preliminary opening would CALL
    # instead of use the snapshot continuation. The fourth menu option remains
    # available at every opponent information set in the final solve.
    posterior = chance[:, :, None] * preliminary[:, None, :]
    posterior = posterior.transpose(2, 0, 1)
    mass = posterior.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        call_value = (posterior * call).sum(axis=1) / mass
        snapshot_value = (posterior * values[..., 0]).sum(axis=1) / mass
    call_preferred = (mass > 0) & (call_value < snapshot_value)
    started = time.perf_counter()
    checkpoints = tuple(sorted(set(args.checkpoints)))
    solved = solve(values, chance, blueprint, max(checkpoints), checkpoints)
    final = solved[max(checkpoints)][0]
    arms = {name: np.asarray(previous[name], dtype=np.float64)
            for name in previous.files}
    arms["M_call"] = final
    arms["M_call_half"] = 0.5 * blueprint + 0.5 * final
    np.savez_compressed(args.output / "opening_policies.npz", **arms)
    summary = {
        "source": str(args.model), "prior_policies": str(args.policies),
        "new_option": "exact immediate opponent CALL at every opening and opponent hand",
        "call_preferred_to_snapshot_for_preliminary_M2000": int(call_preferred.sum()),
        "reachable_opening_opponent_hand_pairs": int((mass > 0).sum()),
        "seconds": time.perf_counter() - started,
        "checkpoints": list(checkpoints),
        "arms": {},
    }
    marginal = chance.sum(axis=1)
    for name, row in arms.items():
        obj, reply = objective(row, values, chance)
        summary["arms"][name] = {
            "predicted_four_option_robust_value": obj,
            "immediate_call_menu_fraction": float(np.mean(reply == 3)),
            "opening_total_variation_from_blueprint": float(
                0.5 * np.sum(marginal[:, None] * np.abs(row - blueprint))),
        }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2),
                                                  encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--policies", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoints", type=int, nargs="+", default=(100, 500, 2000))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
