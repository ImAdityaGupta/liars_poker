"""Stream a representative three-claim B/J value-table shard to disk."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.serialization import load_policy
from scripts.benchmark_cfr69_grouped_leaf_rollouts import grouped_first_rollout
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution
from scripts.run_cfr69_start_depth3_pilot import rollout_three_claim_prefix


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--j-policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--histories", type=int, default=1000)
    parser.add_argument("--reps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=409)
    parser.add_argument("--random-device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float32")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=200)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    engines = (BatchedOpeningRollout(str(args.blueprint), "cuda"),
               BatchedOpeningRollout(str(args.blueprint), "cuda",
                                     opponent=str(args.j_policy)))
    _, spec = load_policy(str(args.blueprint))
    pairs, _ = deal_distribution(spec, engines[0].hands)
    triples = np.asarray(list(combinations(range(engines[0].n_claims), 3)),
                         dtype=np.uint8)
    rng = np.random.default_rng(args.seed)
    gpu_rng = torch.Generator(device="cuda").manual_seed(args.seed)
    selected = (np.arange(len(triples)) if args.histories == 0 else
                np.sort(rng.choice(len(triples), size=args.histories, replace=False)))
    h0 = np.repeat(pairs[:, 0].astype(np.uint8), args.reps)
    h1 = np.repeat(pairs[:, 1].astype(np.uint8), args.reps)
    value_path = args.output / "values.npy"
    progress_path = args.output / "progress.pt"
    progress_json = args.output / "progress.json"
    if args.resume:
        if args.random_device != "cuda":
            raise ValueError("Resuming currently requires GPU random draws")
        state = torch.load(progress_path, map_location="cpu", weights_only=True)
        values = np.lib.format.open_memmap(value_path, mode="r+")
        if values.shape != (len(selected), len(pairs), len(engines)) or str(values.dtype) != args.dtype:
            raise ValueError("Existing value table shape or dtype differs")
        if not np.array_equal(np.load(args.output / "public_indices.npy"), selected):
            raise ValueError("Existing public-history selection differs")
        if state["reps"] != args.reps or state["seed"] != args.seed:
            raise ValueError("Existing sample settings differ")
        gpu_rng.set_state(state["gpu_rng_state"])
        start_index = state["next_index"]
    else:
        values = np.lib.format.open_memmap(
            value_path, mode="w+", dtype=args.dtype,
            shape=(len(selected), len(pairs), len(engines)))
        np.save(args.output / "public_indices.npy", selected)
        np.save(args.output / "hand_pairs.npy", pairs.astype(np.uint8))
        state = {"elapsed_seconds": 0.0, "sample_seconds": 0.0,
                 "rollout_seconds": 0.0, "write_seconds": 0.0}
        start_index = 0
    started = time.perf_counter()
    baseline_elapsed = state["elapsed_seconds"]
    sample_seconds = state["sample_seconds"]
    rollout_seconds = state["rollout_seconds"]
    write_seconds = state["write_seconds"]
    checks = []
    for at in range(start_index, len(selected)):
        public_index = selected[at]
        triple = tuple(map(int, triples[public_index]))
        start = time.perf_counter()
        if args.random_device == "cuda":
            uniforms = torch.rand((len(h0), engines[0].n_claims),
                                  device="cuda", generator=gpu_rng)
            torch.cuda.synchronize()
        else:
            uniforms = rng.random((len(h0), engines[0].n_claims), dtype=np.float32)
        sample_seconds += time.perf_counter() - start
        for option, engine in enumerate(engines):
            start = time.perf_counter()
            result = grouped_first_rollout(engine, h0, h1, triple, uniforms)
            torch.cuda.synchronize()
            rollout_seconds += time.perf_counter() - start
            if at in (0, len(selected) // 2, len(selected) - 1):
                claims = np.broadcast_to(np.asarray(triple, dtype=np.uint8),
                                         (len(h0), 3))
                baseline = rollout_three_claim_prefix(engine, h0, h1,
                                                      claims, uniforms)
                difference = np.abs(result - baseline)
                checks.append({"option": option, "claims": triple,
                               "mean_abs": float(difference.mean()),
                               "max_abs": float(difference.max()),
                               "rows_over_1e-4": int(np.count_nonzero(difference > 1e-4))})
            start = time.perf_counter()
            values[at, :, option] = result.reshape(len(pairs), args.reps).mean(axis=1)
            write_seconds += time.perf_counter() - start
        if (at + 1) % args.checkpoint_every == 0 or at + 1 == len(selected):
            values.flush()
            if args.random_device == "cuda":
                state = {"next_index": at + 1, "reps": args.reps,
                         "seed": args.seed, "gpu_rng_state": gpu_rng.get_state(),
                         "elapsed_seconds": baseline_elapsed +
                         time.perf_counter() - started,
                         "sample_seconds": sample_seconds,
                         "rollout_seconds": rollout_seconds,
                         "write_seconds": write_seconds}
                temporary = progress_path.with_suffix(".tmp")
                torch.save(state, temporary)
                os.replace(temporary, progress_path)
            progress = {"stage": "table", "status": "complete" if at + 1 == len(selected) else "running",
                        "completed_histories": at + 1, "total_histories": len(selected),
                        "public_index": int(public_index), "claims": triple,
                        "reps": args.reps, "options": ["B", "J"],
                        "elapsed_seconds": baseline_elapsed + time.perf_counter() - started,
                        "sample_seconds": sample_seconds,
                        "rollout_seconds": rollout_seconds,
                        "write_seconds": write_seconds}
            temporary_json = progress_json.with_suffix(".tmp")
            temporary_json.write_text(json.dumps(progress), encoding="utf-8")
            os.replace(temporary_json, progress_json)
            print(f"{at + 1}/{len(selected)} histories, "
                  f"{time.perf_counter() - started:.1f}s", flush=True)
    values.flush()
    total_seconds = baseline_elapsed + time.perf_counter() - started
    metrics = {"histories": len(selected), "hand_pairs": len(pairs),
               "options": ("B", "J"), "reps": args.reps,
               "random_device": args.random_device,
               "dtype": args.dtype,
               "total_seconds": total_seconds,
               "sample_seconds": sample_seconds,
               "rollout_seconds": rollout_seconds,
               "write_seconds": write_seconds,
               "projected_full_seconds": total_seconds * len(triples) / len(selected),
               "checks": checks}
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2),
                                               encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
