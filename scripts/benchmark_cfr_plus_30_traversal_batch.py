#!/usr/bin/env python3
"""Short fixed-root traversal-batch sweep for the 30-claim GPU trainer."""

import argparse
import json
import time

import torch

from scripts.run_cfr_plus_30_5090 import make_trainer


ROOTS = (9856, 39296)
BATCHES = (1024, 2048, 4096, 8192)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-seconds", type=float, default=160)
    parser.add_argument("--batches", type=int, nargs="+", default=BATCHES)
    parser.add_argument("--extra-batches", type=int, nargs="*", default=())
    args = parser.parse_args()
    if not args.batches or any(batch <= 0 for batch in (*args.batches, *args.extra_batches)):
        parser.error("Batch sizes must be positive")

    torch.set_num_threads(2)
    trainer = make_trainer({
        "seed": 17,
        "regret_batch_size": 4096,
        "regret_train_steps": 24,
        "strategy_train_steps": 6,
        "regret_buffer_capacity": 8_000_000,
        "strategy_buffer_capacity": 8_000_000,
        "traversal_batch_size": 1024,
    })
    started = time.monotonic()
    for _ in range(3):
        trainer.run_iteration(traversals_per_player=ROOTS)
    batches = tuple(args.batches)
    measurements = {batch: [] for batch in (*batches, *args.extra_batches)}
    for batch in batches + tuple(reversed(batches)) + tuple(args.extra_batches):
        if time.monotonic() - started >= args.max_seconds:
            break
        trainer.traversal_batch_size = batch
        torch.cuda.reset_peak_memory_stats()
        iteration_started = time.perf_counter()
        try:
            result = trainer.run_iteration(traversals_per_player=ROOTS)
        except torch.cuda.OutOfMemoryError:
            print(json.dumps({"batch": batch, "error": "cuda_out_of_memory"}), flush=True)
            break
        torch.cuda.synchronize()
        measurement = {
            "batch": batch,
            "iteration": trainer.iteration,
            "wall_s": time.perf_counter() - iteration_started,
            "traversal_s": result["timing"]["traversal_s"],
            "roots_per_traversal_s": sum(ROOTS) / result["timing"]["traversal_s"],
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
            "regret_records": result["new_regret_records"],
        }
        measurements[batch].append(measurement)
        print(json.dumps(measurement), flush=True)
    print(json.dumps({"measurements": measurements}), flush=True)
    print(json.dumps({"total_s": time.monotonic() - started}), flush=True)


if __name__ == "__main__":
    main()
