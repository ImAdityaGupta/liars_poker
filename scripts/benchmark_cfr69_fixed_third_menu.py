"""Time one third-decision resolve with a fixed B/J/Call/R7 menu.

R7 is the frozen full depth-one P2 responder to the M07 policy. No responder
is generated against any candidate from this experiment. P1 follows B after
the chosen third-decision action. This is a timing/convergence pilot: saved
candidates are not automatically installed in a whole-game policy.
"""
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
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout
from scripts.cfr69_continuation_service import ContinuationValueService
from scripts.cfr69_nested_handoff import P1PrefixPolicy, counterfactual_pair_weights
from scripts.run_cfr69_guarded_first_response import root_outside, solve_guarded
from scripts.run_cfr69_online_response_meta import full_d1_reference_engine, guard_scores
from scripts.run_cfr69_online_response_pilot import collect_values


def run(args: argparse.Namespace) -> dict:
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    start = time.perf_counter()
    policy, spec = load_policy(str(args.blueprint))
    br = BatchedLimitedBestResponse(policy, depth=1)
    history = tuple(args.history)
    prefix = P1PrefixPolicy.from_files(args.snapshot / "opening.npy", args.snapshot)
    chance, root_reach = counterfactual_pair_weights(spec, br.hands, prefix, history)
    actions = [-1, *range(history[-1] + 1, br.k)]
    cols = [0, *[claim + 1 for claim in actions[1:]]]
    reference = np.asarray(br._probs(sum(1 << c for c in history))[:, cols],
                           dtype=np.float32)
    reference /= reference.sum(axis=1, keepdims=True)

    r7_source = P1PrefixPolicy.from_files(args.r7_snapshot / "opening.npy",
                                         args.r7_snapshot)
    engines = {
        "B": BatchedOpeningRollout(str(args.blueprint), args.device),
        "J": BatchedOpeningRollout(str(args.blueprint), args.device,
                                   opponent=str(args.j_policy)),
        "R7": full_d1_reference_engine(args.blueprint, args.device, r7_source,
                                       None, args.history_batch_size),
    }
    setup_seconds = time.perf_counter() - start
    options = ("B", "J", "Call", "R7")

    def value_table(reps: int, seed: int):
        service = ContinuationValueService(engines, reps=reps,
                                           batch_size=args.batch_size, seed=seed)
        columns = []
        timing = {}
        for option in options:
            began = time.perf_counter()
            column, observed_actions = collect_values(
                service, br, history, chance, (option,))
            if observed_actions != actions:
                raise AssertionError("Local actions changed across columns")
            columns.append(column)
            timing[option] = {
                "seconds": time.perf_counter() - began,
                "rollout_rows_cumulative": service.rollout_rows,
                "suffix_inference_seconds_cumulative": service.inference_seconds,
            }
            print(json.dumps({"stage": "values", "reps": reps,
                              "option": option, **timing[option]}), flush=True)
        return np.concatenate(columns, axis=3), timing, service.rollout_rows

    train_values, train_times, train_rows = value_table(args.reps, args.seed)
    validation_values, validation_times, validation_rows = value_table(
        args.heldout_reps, args.seed + 1_000_003)
    outside = root_outside(train_values, chance, reference)
    candidates = {}
    for updates in args.cfr_iterations:
        began = time.perf_counter()
        candidate, entry, menu = solve_guarded(
            train_values, chance, reference, outside,
            iterations=updates, device=args.device)
        if args.device == "cuda":
            torch.cuda.synchronize()
        solve_seconds = time.perf_counter() - began
        _, checks = guard_scores(validation_values, chance, reference,
                                 [candidate], args.guard_tolerance)
        np.save(args.output / f"candidate_{updates:05d}.npy", candidate)
        np.save(args.output / f"entry_{updates:05d}.npy", entry)
        np.save(args.output / f"menu_{updates:05d}.npy", menu)
        candidates[str(updates)] = {"solve_seconds": solve_seconds,
                                    "heldout": checks[0]}
        print(json.dumps({"stage": "cfr", "updates": updates,
                          **candidates[str(updates)]}), flush=True)
    if len(args.cfr_iterations) > 1:
        low = np.load(args.output / f"candidate_{args.cfr_iterations[0]:05d}.npy")
        high = np.load(args.output / f"candidate_{args.cfr_iterations[-1]:05d}.npy")
        hand_mass = chance.sum(axis=1)
        candidates["comparison"] = {
            "weighted_action_tv": float(np.dot(
                hand_mass, .5 * np.abs(low - high).sum(axis=1))),
            "max_action_tv": float((.5 * np.abs(low - high).sum(axis=1)).max()),
        }
    output = {
        "root": list(history), "root_counterfactual_reach": root_reach,
        "m08_snapshot": str(args.snapshot), "r7_source_snapshot": str(args.r7_snapshot),
        "menu": list(options), "p1_after_cut": "B", "new_responders": 0,
        "setup_seconds": setup_seconds, "train_reps": args.reps,
        "heldout_reps": args.heldout_reps, "train_rollout_rows": train_rows,
        "heldout_rollout_rows": validation_rows,
        "train_column_timings": train_times,
        "heldout_column_timings": validation_times,
        "candidates": candidates,
        "elapsed_seconds": time.perf_counter() - start,
        "guard_is_sampled_restricted_game_only": True,
    }
    (args.output / "metrics.json").write_text(json.dumps(output, indent=2),
                                                encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--j-policy", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--r7-snapshot", type=Path, required=True)
    parser.add_argument("--history", type=int, nargs=4, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--reps", type=int, default=4)
    parser.add_argument("--heldout-reps", type=int, default=8)
    parser.add_argument("--cfr-iterations", type=int, nargs="+", default=[100, 500])
    parser.add_argument("--guard-tolerance", type=float, default=0.002)
    parser.add_argument("--batch-size", type=int, default=32768)
    parser.add_argument("--history-batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261022)
    args = parser.parse_args()
    if (min(args.reps, args.heldout_reps, args.batch_size,
            args.history_batch_size, *args.cfr_iterations) < 1 or
            args.guard_tolerance < 0 or
            args.cfr_iterations != sorted(set(args.cfr_iterations))):
        parser.error("Expected positive counts, unique increasing CFR updates, and nonnegative guard")
    run(args)


if __name__ == "__main__":
    main()
