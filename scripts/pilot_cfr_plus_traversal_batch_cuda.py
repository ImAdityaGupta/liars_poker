#!/usr/bin/env python3
"""Short isolated GPU traversal-batch screen for the 18/30-claim recipes."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from scripts.pilot_cfr_plus_recipe_efficiency import SPECS


def require_idle_gpu() -> None:
    output = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=pid",
        "--format=csv,noheader,nounits",
    ], text=True).strip()
    other_pids = [pid for pid in output.splitlines() if pid.isdigit() and int(pid) != os.getpid()]
    if other_pids:
        raise RuntimeError(f"GPU is in use by PIDs {', '.join(other_pids)}; wait for active trainers")


def make_trainer(spec_name: str, batch: int, regret_capacity: int,
                 strategy_capacity: int, call_averaging: bool) -> DeepCFRPlusTrainer:
    width = 512 if spec_name == "18" else 2048
    strategy_width = 256 if spec_name == "18" else 512
    return DeepCFRPlusTrainer(
        SPECS[spec_name], device="cuda", seed=17,
        regret_hidden_sizes=(width, width),
        strategy_hidden_sizes=(strategy_width, strategy_width),
        learning_rate=1e-3, batch_size=1024,
        regret_train_steps=24, strategy_train_steps=6,
        regret_buffer_capacity=regret_capacity,
        strategy_buffer_capacity=strategy_capacity,
        regret_target_mode="aggregate_then_clip",
        regret_accumulation_mode="cumulative",
        regret_increment_reach_mode="none",
        regret_positive_weight=0.0, strategy_weighting="linear",
        traversal_backend="gpu_native", traversal_batch_size=batch,
        device_replay=True, strategy_replay_device="cpu",
        fused_optimizer=spec_name == "18", validation_fraction=0.0,
        call_averaging=call_averaging,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", choices=SPECS, required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=[256, 512, 1024])
    parser.add_argument("--roots", type=int, default=1024)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--regret-capacity", type=int, default=400_000)
    parser.add_argument("--strategy-capacity", type=int, default=100_000)
    parser.add_argument("--call-averaging", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    if args.roots <= 0 or args.iterations < 2 or min(args.batches) <= 0:
        parser.error("Require positive roots and batches, and at least two iterations")
    require_idle_gpu()
    torch.set_num_threads(2)
    results = []
    for batch in args.batches:
        require_idle_gpu()
        trainer = None
        try:
            trainer = make_trainer(args.spec, batch, args.regret_capacity,
                                   args.strategy_capacity, args.call_averaging)
            free, total = torch.cuda.mem_get_info()
            if free < 2 * 1024**3:
                raise MemoryError(f"Only {free / 1024**3:.2f} GiB GPU memory free")
            torch.cuda.reset_peak_memory_stats()
            times = []
            traversals = []
            for _ in range(args.iterations):
                started = time.perf_counter()
                row = trainer.run_iteration(traversals_per_player=args.roots)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - started)
                traversals.append(row["timing"]["traversal_s"])
            results.append({
                "batch": batch,
                "status": "ok",
                "mean_iteration_s_after_warmup": sum(times[1:]) / len(times[1:]),
                "mean_traversal_s_after_warmup": sum(traversals[1:]) / len(traversals[1:]),
                "gpu_peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
                "gpu_peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
                "last_regret_records": row["new_regret_records"],
                "last_strategy_records": row["new_strategy_records"],
            })
        except (torch.cuda.OutOfMemoryError, MemoryError) as error:
            results.append({"batch": batch, "status": "failed", "error": str(error)[:500]})
        finally:
            del trainer
            gc.collect()
            torch.cuda.empty_cache()
    report = {
        "spec": args.spec,
        "roots_per_player": args.roots,
        "iterations": args.iterations,
        "call_averaging": args.call_averaging,
        "strategy_replay_device": "cpu",
        "results": results,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
