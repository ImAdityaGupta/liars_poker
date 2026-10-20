#!/usr/bin/env python3
"""Compare complete 30-claim GPU iterations using both strategy reservoirs."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from scripts.run_cfr_plus_30_5090 import make_trainer


def run_arm(mode: str, roots: int, repeats: int, capacity: int) -> dict:
    config = {
        "seed": 17,
        "regret_batch_size": 4096,
        "regret_train_steps": 24,
        "strategy_train_steps": 6,
        "regret_buffer_capacity": 2_000_000,
        "strategy_buffer_capacity": capacity,
        "traversal_batch_size": min(roots, 1024),
        "strategy_reservoir_sampler": mode,
    }
    trainer = make_trainer(config)
    warmup = trainer.run_iteration(traversals_per_player=roots)
    for buffer in trainer.strategy_buffers:
        if buffer.size == 0:
            raise RuntimeError("Warmup generated no strategy records")
        if buffer.size < buffer.capacity:
            buffer.features[buffer.size:].copy_(buffer.features[0].expand(buffer.capacity - buffer.size, -1))
            buffer.targets[buffer.size:].copy_(buffer.targets[0].expand(buffer.capacity - buffer.size, -1))
            buffer.legal_masks[buffer.size:].copy_(buffer.legal_masks[0].expand(buffer.capacity - buffer.size, -1))
            buffer.weights[buffer.size:].copy_(buffer.weights[0].expand(buffer.capacity - buffer.size))
            buffer.size = buffer.capacity
        buffer.seen = buffer.capacity * 10_000
    timings = []
    for iteration in range(repeats):
        torch.cuda.synchronize()
        started = time.perf_counter()
        report = trainer.run_iteration(traversals_per_player=roots)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        timings.append(elapsed)
        print(f"{mode}: iteration={iteration + 1} elapsed_s={elapsed:.3f}", flush=True)
    result = {
        "mode": mode,
        "roots_per_player": roots,
        "capacity": capacity,
        "synthetic_seen": capacity * 10_000,
        "warmup_iteration_s": warmup.get("iteration_s"),
        "iteration_s": timings,
        "mean_iteration_s": sum(timings) / len(timings),
        "last_training_timing": report.get("timing"),
    }
    del trainer
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--roots", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--capacity", type=int, default=200_000)
    args = parser.parse_args()
    if min(args.roots, args.repeats, args.capacity) <= 0:
        parser.error("Roots, repeats, and capacity must be positive")
    torch.set_num_threads(2)
    results = [run_arm(mode, args.roots, args.repeats, args.capacity)
               for mode in ("current", "skip_ahead")]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
