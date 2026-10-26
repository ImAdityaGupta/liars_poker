"""Sweep same-claim CUDA root batches against the serial CFR+ implementation."""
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
from scripts.cfr69_nested_handoff import P1PrefixPolicy, counterfactual_pair_weights
from scripts.solve_cfr69_call_horizon_cfr import (
    solve_call_horizon_cfr, solve_call_horizon_cfr_batch)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--root-records", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--claims", nargs="+", type=int, default=[32, 62])
    ap.add_argument("--roots", type=int, default=32)
    ap.add_argument("--iterations", type=int, default=1000)
    ap.add_argument("--batch-sizes", nargs="+", type=int,
                    default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--precision", choices=["float32", "float64"],
                    default="float32")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    base, spec = load_policy(str(args.blueprint))
    br = BatchedLimitedBestResponse(base, depth=1)
    truth = np.stack(br.truth)
    prefix = P1PrefixPolicy.from_files(args.snapshot / "opening.npy",
                                       args.snapshot / "response.npy")
    records = json.loads(args.root_records.read_text(encoding="utf-8"))
    result = {"device": args.device, "precision": args.precision,
              "iterations": args.iterations,
              "roots_per_claim": args.roots, "claims": {}}
    path = args.output / "results.json"

    for last in args.claims:
        chosen = sorted((row for row in records if len(row["history"]) == 4
                         and row["history"][-1] == last
                         and row.get("status") != "forced_call"),
                        key=lambda row: -row["root_mass"])[:args.roots]
        if len(chosen) < args.roots:
            raise ValueError(f"Only {len(chosen)} usable roots at claim {last}")
        chances = []
        references = []
        histories = []
        for row in chosen:
            history = tuple(row["history"])
            hid = sum(1 << claim for claim in history)
            chance, _ = counterfactual_pair_weights(spec, br.hands, prefix, history)
            columns = [0, *(claim + 1 for claim in range(last + 1, br.k))]
            reference = br._probs(hid)[:, columns].astype(np.float64)
            reference /= reference.sum(axis=1, keepdims=True)
            chances.append(chance)
            references.append(reference)
            histories.append(history)
        chances = np.stack(chances)
        references = np.stack(references)
        section = {"histories": histories, "actions": br.k - last,
                   "batches": [], "agreement": []}
        result["claims"][str(last)] = section
        for size in args.batch_sizes:
            if size > len(chosen):
                continue
            if args.device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            began = time.perf_counter()
            policies = []
            all_audits = []
            solve_seconds = 0.
            for start in range(0, len(chosen), size):
                end = min(start + size, len(chosen))
                policy, audits = solve_call_horizon_cfr_batch(
                    chances[start:end], truth, last, references[start:end],
                    iterations=args.iterations, device=args.device,
                    audit=size == max(args.batch_sizes),
                    precision=args.precision)
                policies.append(policy)
                all_audits.extend(audits)
                solve_seconds += audits[0]["seconds"]
            wall_seconds = time.perf_counter() - began
            policies = np.concatenate(policies)
            memory = (torch.cuda.max_memory_allocated() if
                      args.device.startswith("cuda") else None)
            entry = {"batch_size": size, "root_count": len(chosen),
                     "solver_seconds": solve_seconds,
                     "wall_seconds": wall_seconds,
                     "seconds_per_root": wall_seconds / len(chosen),
                     "peak_cuda_bytes": memory}
            section["batches"].append(entry)
            print(json.dumps({"claim": last, **entry}), flush=True)
            # Check the real-root policy and audit against the established
            # single-root path. Do not pay for 32 individual audit solves.
            if size == max(args.batch_sizes):
                for index in (0, len(chosen) // 2, len(chosen) - 1):
                    single, single_audit = solve_call_horizon_cfr(
                        chances[index], truth, last, references[index],
                        iterations=args.iterations, device=args.device)
                    singleton, singleton_audits = solve_call_horizon_cfr_batch(
                        chances[index:index + 1], truth, last,
                        references[index:index + 1],
                        iterations=args.iterations, device=args.device,
                        precision=args.precision)
                    keys = ("reference_value", "duality_gap", "min_hand_gain",
                            "entered_value", "root_entry_probability")
                    check = {"root_index": index, "history": histories[index],
                             "max_policy_difference": float(np.max(np.abs(
                                 single - policies[index]))),
                             "max_policy_difference_singleton": float(np.max(
                                 np.abs(policies[index] - singleton[0]))),
                             "max_policy_difference_f32_single": float(np.max(
                                 np.abs(single - singleton[0]))),
                             "max_audit_difference": float(max(abs(
                                 single_audit[key] - all_audits[index][key])
                                 for key in keys)),
                             "max_audit_difference_singleton": float(max(abs(
                                 single_audit[key] - singleton_audits[0][key])
                                 for key in keys)),
                             "single_gap": single_audit["duality_gap"],
                             "batched_gap": all_audits[index]["duality_gap"],
                             "single_entered_value": single_audit["entered_value"],
                             "batched_entered_value": all_audits[index]["entered_value"]}
                    section["agreement"].append(check)
                    print(json.dumps({"claim": last, **check}), flush=True)
            path.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
