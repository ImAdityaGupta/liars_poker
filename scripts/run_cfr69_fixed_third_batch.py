"""Budgeted sparse third-decision resolves with one frozen B/J/Call/R7 menu.

One process shares loaded networks and the frozen R7 responder across roots.
There is no candidate-dependent P2 responder generation. A local candidate is
saved only if it passes an independent sampled guard check; this is not an
exact safety guarantee. Write status after every root for the dashboard.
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
from scripts.build_cfr69_sparse_third_snapshot import build
from scripts.cfr69_continuation_service import ContinuationValueService
from scripts.cfr69_nested_handoff import P1PrefixPolicy, counterfactual_pair_weights
from scripts.evaluate_cfr69_sparse_third import paired_fixed
from scripts.run_cfr69_guarded_first_response import root_outside, solve_guarded
from scripts.run_cfr69_online_response_meta import full_d1_reference_engine, guard_scores
from scripts.run_cfr69_online_response_pilot import collect_values
from scripts.cfr69_sparse_third import DenseFirstResponseOverlay, SparseThirdDecisionOverlay
from scripts.evaluate_cfr69_nested_first import load_snapshot

OPTIONS = ("B", "J", "Call", "R7")


def atomic_json(path: Path, value: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temp.replace(path)


def ordered_roots(discovery: dict) -> tuple[list[tuple[int, ...]], dict[str, dict]]:
    mass: dict[tuple[int, ...], float] = {}
    by_opponent = {}
    for name, result in discovery["results"].items():
        by_opponent[name] = {tuple(item["history"]): float(item["mass"])
                             for item in result["roots"]}
        for root, value in by_opponent[name].items():
            if root[-1] < 68:
                mass[root] = mass.get(root, 0.0) + value
    return sorted(mass, key=lambda root: (-mass[root], root)), by_opponent


def run(args: argparse.Namespace) -> dict:
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    discovery = json.loads(args.discovery.read_text(encoding="utf-8"))
    roots, root_mass = ordered_roots(discovery)
    if not roots:
        raise ValueError("Discovery has no eligible roots")
    policy, spec = load_policy(str(args.blueprint))
    br = BatchedLimitedBestResponse(policy, depth=1)
    prefix = P1PrefixPolicy.from_files(args.snapshot / "opening.npy", args.snapshot)
    r7_source = P1PrefixPolicy.from_files(args.r7_snapshot / "opening.npy",
                                         args.r7_snapshot)
    engines = {
        "B": BatchedOpeningRollout(str(args.blueprint), args.device),
        "J": BatchedOpeningRollout(str(args.blueprint), args.device,
                                   opponent=str(args.j_policy)),
        "R7": full_d1_reference_engine(args.blueprint, args.device, r7_source,
                                       None, args.history_batch_size),
    }
    status_path = args.output / "status.json"
    status = (json.loads(status_path.read_text(encoding="utf-8"))
              if status_path.exists() else {
                  "status": "starting", "processed": 0, "accepted": 0,
                  "rejected": 0, "errors": [], "roots": [], "evaluations": [],
                  "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              })
    status.update({"menu": list(OPTIONS), "r7_source": str(args.r7_snapshot),
                   "root_candidates": len(roots), "root_budget": args.max_roots,
                   "hours_budget": args.max_hours, "train_reps": args.reps,
                   "heldout_reps": args.heldout_reps,
                   "cfr_updates": args.cfr_iterations,
                   "discovery_games": {name: result["games"]
                                       for name, result in discovery["results"].items()},
                   "discovery_third_reach": {
                       name: result["third_decision_reach_mass"]
                       for name, result in discovery["results"].items()}})
    accepted = [args.output / "roots" / "_".join(map(str, item["root"]))
                for item in status["roots"] if item["accepted"]]
    seen = {tuple(item["root"]) for item in status["roots"]}
    started = time.perf_counter()

    def refresh(phase: str) -> None:
        status["status"] = phase
        status["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        status["elapsed_seconds_session"] = time.perf_counter() - started
        status["covered_reach"] = {
            name: float(sum(masses.get(tuple(item["root"]), 0.0)
                            for item in status["roots"] if item["accepted"]))
            for name, masses in root_mass.items()}
        atomic_json(status_path, status)
        print(json.dumps({"stage": phase, "processed": status["processed"],
                          "accepted": status["accepted"],
                          "covered_reach": status["covered_reach"],
                          "last_root": status.get("last_root")}), flush=True)

    def freeze_and_evaluate() -> None:
        if not accepted:
            refresh("no_accepted_roots_yet")
            return
        tag = f"roots_{status['processed']:05d}"
        destination = args.output / "snapshots" / tag
        if not (destination / "metadata.json").exists():
            build(args.snapshot, accepted, destination)
        status["latest_snapshot"] = str(destination)
        if any(item["processed"] == status["processed"]
               for item in status["evaluations"]):
            return
        refresh("evaluating")
        overlay = SparseThirdDecisionOverlay.load(
            destination, claim_count=br.k, hand_count=len(br.hands),
            device=args.device)
        opening, _ = load_snapshot(args.snapshot, len(br.hands), br.k)
        first = DenseFirstResponseOverlay(np.load(args.snapshot / "response.npy"),
                                          claim_count=br.k,
                                          hand_count=len(br.hands),
                                          device=args.device)
        result = paired_fixed(args, opening, first, overlay, spec, br.hands)
        status["evaluations"].append({"processed": status["processed"],
                                      "accepted": status["accepted"],
                                      "snapshot": str(destination),
                                      "fixed": result,
                                      "covered_reach": status["covered_reach"].copy()})
        refresh("running")

    refresh("running")
    for root in roots:
        if root in seen:
            continue
        if (status["processed"] >= args.max_roots or
                time.perf_counter() - started >= args.max_hours * 3600):
            break
        root_started = time.perf_counter()
        tag = "_".join(map(str, root))
        artifact = args.output / "roots" / tag
        artifact.mkdir(parents=True, exist_ok=True)
        status["last_root"] = list(root)
        refresh("valuing_root")
        try:
            chance, reach = counterfactual_pair_weights(spec, br.hands,
                                                         prefix, root)
            actions = [-1, *range(root[-1] + 1, br.k)]
            columns = [0, *[claim + 1 for claim in actions[1:]]]
            reference = np.asarray(br._probs(sum(1 << c for c in root))[:, columns],
                                   dtype=np.float32)
            reference /= reference.sum(axis=1, keepdims=True)
            r7_prepare_seconds = engines["R7"].prepare_first_responder_choices(root)
            stream_metrics = {}
            value_tables = []
            for stream, reps, seed in (("train", args.reps, args.seed),
                                       ("heldout", args.heldout_reps,
                                        args.seed + 1_000_003)):
                service = ContinuationValueService(
                    engines, reps=reps, batch_size=args.value_batch,
                    seed=seed + status["processed"] * 1_000_033)
                values = []
                timing = {}
                for option in OPTIONS:
                    then = time.perf_counter()
                    column, observed = collect_values(service, br, root, chance,
                                                      (option,))
                    if observed != actions:
                        raise AssertionError("Action mismatch")
                    values.append(column)
                    timing[option] = time.perf_counter() - then
                value_tables.append(np.concatenate(values, axis=3))
                stream_metrics[stream] = {"seconds_by_option": timing,
                                          "rollout_rows": service.rollout_rows}
            train, heldout = value_tables
            outside = root_outside(train, chance, reference)
            then = time.perf_counter()
            candidate, _, _ = solve_guarded(
                train, chance, reference, outside,
                iterations=args.cfr_iterations, device=args.device)
            if args.device == "cuda":
                torch.cuda.synchronize()
            solve_seconds = time.perf_counter() - then
            _, checks = guard_scores(heldout, chance, reference,
                                     [candidate], args.guard_tolerance)
            approved = bool(checks[0]["eligible"])
            np.save(artifact / "candidate.npy", candidate)
            if approved:
                np.save(artifact / "response.npy", candidate)
            record = {"root": list(root), "accepted": approved,
                      "observed_mass_by_opponent": {
                          name: masses.get(root, 0.0)
                          for name, masses in root_mass.items()},
                      "root_counterfactual_reach": reach,
                      "seconds": time.perf_counter() - root_started,
                      "r7_prepare_seconds": r7_prepare_seconds,
                      "solve_seconds": solve_seconds,
                      "streams": stream_metrics, "heldout": checks[0]}
            atomic_json(artifact / "summary.json", {
                "root": list(root), "actions": actions,
                "saved_response_candidate": 1 if approved else 0,
                "audit_passed": None, "validation": checks[0],
                "fixed_menu": list(OPTIONS),
                "no_new_responders": True, "p1_after_cut": "B",
                "sampled_guard_only": True, "timing": record,
            })
            if approved:
                accepted.append(artifact)
                status["accepted"] += 1
            else:
                status["rejected"] += 1
            status["roots"].append(record)
            status["processed"] += 1
            seen.add(root)
            engines["R7"].later_choices.clear()
            engines["R7"].clear_first_responder_choices()
            refresh("running")
            if status["processed"] % args.eval_every == 0:
                freeze_and_evaluate()
        except Exception as error:
            engines["R7"].clear_first_responder_choices()
            status["errors"].append({"root": list(root),
                                     "error": f"{type(error).__name__}: {error}"})
            refresh("root_error")
            if len(status["errors"]) >= args.max_errors:
                raise
    freeze_and_evaluate()
    refresh("complete")
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--j-policy", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--r7-snapshot", type=Path, required=True)
    parser.add_argument("--discovery", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--max-roots", type=int, default=500)
    parser.add_argument("--max-hours", type=float, default=8)
    parser.add_argument("--reps", type=int, default=4)
    parser.add_argument("--heldout-reps", type=int, default=8)
    parser.add_argument("--cfr-iterations", type=int, default=500)
    parser.add_argument("--guard-tolerance", type=float, default=0.002)
    parser.add_argument("--value-batch", type=int, default=32768)
    parser.add_argument("--history-batch-size", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--games", type=int, default=131072)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--max-errors", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20261022)
    args = parser.parse_args()
    if (min(args.max_roots, args.max_hours, args.reps, args.heldout_reps,
            args.cfr_iterations, args.value_batch, args.eval_every,
            args.games, args.batch, args.max_errors) <= 0 or
            args.guard_tolerance < 0):
        parser.error("Expected positive budgets and nonnegative guard tolerance")
    run(args)


if __name__ == "__main__":
    main()
