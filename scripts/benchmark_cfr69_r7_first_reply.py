"""Compare frozen R7 continuation values with and without first-reply lookup."""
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
from scripts.cfr69_continuation_service import ContinuationValueService
from scripts.cfr69_nested_handoff import P1PrefixPolicy, counterfactual_pair_weights
from scripts.run_cfr69_online_response_meta import full_d1_reference_engine
from scripts.run_cfr69_online_response_pilot import collect_values


def run(args) -> dict:
    torch.set_num_threads(1)
    policy, spec = load_policy(str(args.blueprint))
    br = BatchedLimitedBestResponse(policy, depth=1)
    prefix = P1PrefixPolicy.from_files(args.snapshot / "opening.npy", args.snapshot)
    r7_source = P1PrefixPolicy.from_files(args.r7_snapshot / "opening.npy",
                                         args.r7_snapshot)
    results = []
    for history in args.histories:
        root = tuple(history)
        chance, _ = counterfactual_pair_weights(spec, br.hands, prefix, root)
        modes = {}
        for mode in ("baseline", "precomputed"):
            engine = full_d1_reference_engine(
                args.blueprint, args.device, r7_source, None,
                args.history_batch_size)
            prep_seconds = (engine.prepare_first_responder_choices(root)
                            if mode == "precomputed" else 0.0)
            streams = []
            tables = []
            for reps, seed in ((args.reps, args.seed),
                               (args.heldout_reps, args.seed + 1_000_003)):
                service = ContinuationValueService({"R7": engine}, reps=reps,
                                                   batch_size=args.batch_size,
                                                   seed=seed)
                started = time.perf_counter()
                values, _ = collect_values(service, br, root, chance, ("R7",))
                if args.device == "cuda":
                    torch.cuda.synchronize()
                streams.append({"reps": reps, "seconds": time.perf_counter() - started,
                                "rollout_rows": service.rollout_rows,
                                "suffix_inference_seconds": service.inference_seconds})
                tables.append(values)
            modes[mode] = {"prepare_seconds": prep_seconds,
                           "streams": streams, "tables": tables}
            print(json.dumps({"root": root, "mode": mode,
                              "prepare_seconds": prep_seconds,
                              "streams": streams}), flush=True)
        maximum = max(float(np.abs(a - b).max())
                      for a, b in zip(modes["baseline"]["tables"],
                                      modes["precomputed"]["tables"]))
        if maximum > 1e-6:
            raise AssertionError(f"R7 values changed at {root}: {maximum}")
        baseline_seconds = sum(s["seconds"] for s in modes["baseline"]["streams"])
        optimized_seconds = (modes["precomputed"]["prepare_seconds"] +
                             sum(s["seconds"] for s in modes["precomputed"]["streams"]))
        results.append({"root": root, "max_value_difference": maximum,
                        "baseline_seconds": baseline_seconds,
                        "optimized_seconds": optimized_seconds,
                        "speedup": baseline_seconds / optimized_seconds,
                        "baseline": {k: v for k, v in modes["baseline"].items()
                                     if k != "tables"},
                        "precomputed": {k: v for k, v in modes["precomputed"].items()
                                        if k != "tables"}})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--r7-snapshot", type=Path, required=True)
    parser.add_argument("--histories", type=int, nargs=4, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--reps", type=int, default=4)
    parser.add_argument("--heldout-reps", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32768)
    parser.add_argument("--history-batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261022)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
