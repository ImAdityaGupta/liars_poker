"""Build the full depth-one P2 continuation column for nested meta iteration 2.

The P2 responder is frozen against the meta-1 P1 snapshot. It replans at every
later P2 decision; P1 follows B after the three-claim cut. Each value is the
mean over seeded suffix rollouts, with CALL probabilities integrated exactly.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
from datetime import datetime, timezone
from itertools import combinations
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.serialization import load_policy
from scripts.benchmark_cfr69_first_response_leaves import run_prefix
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout
from scripts.evaluate_cfr69_nested_first import load_snapshot
from scripts.run_cfr69_guarded_first_response import OverlayResponder
from scripts.run_cfr69_nested_table_first import write_json


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--base-table", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261022)
    ap.add_argument("--indices", type=int, nargs="*", help="Pilot public indices; omit for all")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--initialize-only", action="store_true",
                    help="Create the complete empty column for parallel workers, then exit")
    ap.add_argument("--checkpoint-every", type=int, default=10)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--partition-base", type=int, default=0)
    ap.add_argument("--responder-cache-size", type=int, default=300_000)
    ap.add_argument("--reach-cache-size", type=int, default=200_000)
    ap.add_argument("--later-choice-cache-size", type=int, default=300_000)
    ap.add_argument("--draw-device", choices=("cpu", "cuda"), default="cpu")
    args = ap.parse_args()
    if (args.reps < 1 or args.checkpoint_every < 1 or args.workers < 1 or
            not 0 <= args.worker_id < args.workers or args.partition_base < 0):
        ap.error("Invalid replicate, checkpoint, or worker settings")
    if args.initialize_only and (args.resume or args.workers != 1 or args.indices is not None):
        ap.error("Initialize-only requires the full table and one worker")
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)

    base, spec = load_policy(str(args.blueprint))
    base.device = torch.device("cuda")
    base.model_p1.to(base.device)
    base.model_p2.to(base.device)
    base.eval()
    engine = BatchedOpeningRollout(str(args.blueprint), "cuda")
    pairs = np.load(args.base_table / "hand_pairs.npy")
    k, n = engine.n_claims, len(engine.hands)
    if pairs.shape != (14160, 2) or pairs.max() >= n:
        raise ValueError("Base-table hand pairs do not match game")
    opening, rows = load_snapshot(args.snapshot, n, k)
    responder = OverlayResponder(base, opening, rows,
                                 cache_size=args.responder_cache_size)
    # The default million-entry reach cache grows across a full-column worker.
    # Bounding it changes only how often identical reach vectors are recomputed.
    responder._reach = lru_cache(maxsize=args.reach_cache_size)(responder._reach_uncached)
    engine.responder = responder
    engine.batch_responder = True
    engine.responder_history_batch_size = 32
    triples = np.asarray(list(combinations(range(k), 3)), dtype=np.uint8)
    selected = (np.arange(len(triples), dtype=np.int32) if args.indices is None else
                np.asarray(sorted(set(args.indices)), dtype=np.int32))
    if args.resume and args.indices is None:
        selected = np.load(args.output / "public_indices.npy")
    if len(selected) == 0 or selected.min() < 0 or selected.max() >= len(triples):
        raise ValueError("Invalid public indices")
    h0 = np.repeat(pairs[:, 0], args.reps).astype(np.uint8)
    h1 = np.repeat(pairs[:, 1], args.reps).astype(np.uint8)
    value_path = args.output / "values.npy"
    parallel = args.workers > 1
    progress_path = (args.output / f"worker_{args.worker_id}.json" if parallel else
                     args.output / "progress.json")
    if args.resume:
        values = np.lib.format.open_memmap(value_path, mode="r+")
        if values.shape != (len(selected), len(pairs)) or not np.array_equal(
                np.load(args.output / "public_indices.npy"), selected):
            raise ValueError("Saved column selection or shape differs")
        if progress_path.exists():
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
            completed_items = int(progress["completed_items"] if parallel else
                                  progress["completed_histories"])
            elapsed_before = float(progress["elapsed_seconds"])
        else:
            completed_items = 0
            elapsed_before = 0.0
    else:
        if parallel:
            raise ValueError("Parallel workers require an existing table and --resume")
        values = np.lib.format.open_memmap(value_path, mode="w+", dtype="float16",
                                           shape=(len(selected), len(pairs)))
        np.save(args.output / "public_indices.npy", selected)
        completed_items = 0
        elapsed_before = 0.0
    if args.initialize_only:
        values.flush()
        write_json(progress_path, {"stage": "full_d1_column", "status": "initialized",
                                   "completed_histories": 0,
                                   "total_histories": len(selected), "reps": args.reps,
                                   "elapsed_seconds": 0.0})
        print(json.dumps({"initialized_histories": len(selected),
                          "hand_pairs": len(pairs), "reps": args.reps}), flush=True)
        return
    work_positions = (list(range(args.partition_base + args.worker_id,
                                 len(selected), args.workers)) if parallel else
                      list(range(len(selected))))
    if completed_items > len(work_positions):
        raise ValueError("Saved worker progress exceeds its partition")
    started = time.perf_counter()
    first_choice_seconds = 0.0
    rollout_seconds = 0.0
    for item in range(completed_items, len(work_positions)):
        at = work_positions[item]
        public_index = int(selected[at])
        c, r, a = map(int, triples[public_index])
        hid = (1 << c) | (1 << r) | (1 << a)
        then = time.perf_counter()
        choices = responder.depth_one_choices_many([hid] * n, np.arange(n), 1,
                                                   history_batch_size=32)
        first_choice_seconds += time.perf_counter() - then
        first_choice_table = torch.full((k, n), -2, device="cuda", dtype=torch.int64)
        first_choice_table[a] = torch.as_tensor(choices.astype(np.int64), device="cuda")
        if args.draw_device == "cuda":
            generator = torch.Generator(device="cuda")
            generator.manual_seed(args.seed + public_index * 1_000_003)
            uniforms = torch.rand((len(h0), k), dtype=torch.float32,
                                  device="cuda", generator=generator)
        else:
            random = np.random.default_rng(np.random.SeedSequence([args.seed, public_index]))
            uniforms = random.random((len(h0), k), dtype=np.float32)
        then = time.perf_counter()
        result = run_prefix(engine, h0, h1, c, r,
                            np.full(len(h0), a, dtype=np.uint8), uniforms,
                            first_choices_by_claim=first_choice_table)
        torch.cuda.synchronize()
        rollout_seconds += time.perf_counter() - then
        if item == completed_items:
            # Use identical batch shapes: sampled claims can differ across GPU
            # inference batch sizes at a floating-point draw threshold.
            check = run_prefix(engine, h0, h1, c, r,
                               np.full(len(h0), a, dtype=np.uint8), uniforms)
            difference = np.abs(result - check)
            print(json.dumps({"check_public_index": public_index,
                              "check_max_abs": float(difference.max()),
                              "check_mismatched_rows": int(np.count_nonzero(difference > 1e-6))}),
                  flush=True)
            if not np.allclose(result, check, rtol=0, atol=1e-6):
                raise AssertionError("Precomputed first choices changed continuation payoffs")
        values[at] = result.reshape(len(pairs), args.reps).mean(axis=1)
        if len(engine.later_choices) > args.later_choice_cache_size:
            engine.later_choices.clear()
        if (item + 1) % args.checkpoint_every == 0 or item + 1 == len(work_positions):
            values.flush()
            # Long-lived workers accumulate CUDA allocator reservations after
            # large responder batches. Release idle blocks at durable rows.
            torch.cuda.empty_cache()
            elapsed = elapsed_before + time.perf_counter() - started
            progress = {"stage": "full_d1_column",
                        "last_update_utc": datetime.now(timezone.utc).isoformat(),
                        "status": "complete" if item + 1 == len(work_positions) else "running",
                        "completed_items": item + 1, "total_items": len(work_positions),
                        "completed_histories": at + 1, "total_histories": len(selected),
                        "public_index": public_index, "claims": [c, r, a],
                        "reps": args.reps, "elapsed_seconds": elapsed,
                        "first_choice_seconds_session": first_choice_seconds,
                        "rollout_seconds_session": rollout_seconds,
                        "cached_later_choices": len(engine.later_choices),
                        "responder_network_rows": responder.network_rows}
            progress["gpu_allocated_mib"] = round(torch.cuda.memory_allocated() / 2**20)
            progress["gpu_reserved_mib"] = round(torch.cuda.memory_reserved() / 2**20)
            write_json(progress_path, progress)
            print(json.dumps(progress), flush=True)
    if parallel:
        return
    metrics = {"histories": len(selected), "hand_pairs": len(pairs),
               "reps": args.reps, "full_depth_one_after_cut": True,
               "snapshot": str(args.snapshot),
               "seconds_session": time.perf_counter() - started,
               "first_choice_seconds_session": first_choice_seconds,
               "rollout_seconds_session": rollout_seconds}
    write_json(args.output / "metrics.json", metrics)
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
