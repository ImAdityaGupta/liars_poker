#!/usr/bin/env python3
"""Isolated 50-iteration GPU timing and memory screen for one recipe arm."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from scripts.run_cfr_plus_18_neural_recipe_ablations import ARMS, make_trainer, roots


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--iterations", type=int, default=50)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError("Benchmark requires the VM GPU")
    trainer = make_trainer(args.arm)
    torch.cuda.reset_peak_memory_stats()
    timings = []
    for i in range(args.iterations):
        start = time.perf_counter()
        row = trainer.run_iteration(traversals_per_player=roots(i, args.arm))
        elapsed = time.perf_counter() - start
        timings.append(elapsed)
        if (i + 1) % 10 == 0:
            print(f"{args.arm} {i+1}/{args.iterations} {elapsed:.3f}s "+
                  f"GPU peak={torch.cuda.max_memory_reserved()/1024**3:.2f}GiB", flush=True)
    reservoir = trainer.strategy_buffers[0]
    d = reservoir.input_dim
    a = reservoir.action_dim
    bytes_per_record = (reservoir.features.element_size() * d +
                        reservoir.targets.element_size() * a +
                        reservoir.legal_masks.element_size() * a +
                        reservoir.weights.element_size())
    if d != trainer.encoder.base_input_dim:
        raise AssertionError("Expanded hand features were stored in the reservoir")
    report = {"arm": args.arm, "iterations": args.iterations,
              "mean_iteration_s": sum(timings[5:]) / max(len(timings) - 5, 1),
              "latest_iteration_s": timings[-1],
              "latest_timing": row["timing"],
              "latest_regret_records": row["new_regret_records"],
              "latest_strategy_records": row["new_strategy_records"],
              "regret_buffer_sizes": row["regret_buffer_sizes"],
              "reservoir_bytes_per_record": bytes_per_record,
              "reservoir_stored_input_dim": d,
              "model_input_dim": trainer.encoder.input_dim,
              "full_reservoir_checkpoint_gib": 2 * 8_000_000 * bytes_per_record / 1024**3,
              "gpu_peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
              "gpu_peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
              "strategy_records_seen": [b.seen for b in trainer.strategy_buffers]}
    print(json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
