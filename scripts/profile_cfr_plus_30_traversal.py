#!/usr/bin/env python3
"""Profile one trained 30-claim traversal batch without saving trainer state."""
from __future__ import annotations

import argparse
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
from liars_poker.algo.neural_cfr_plus_gpu import GPUDeepCFRPlusTraverser


def timed_run(traverser: GPUDeepCFRPlusTraverser, player: int, batch: int,
              *, commit_records: bool) -> float:
    torch.cuda.synchronize()
    started = time.perf_counter()
    traverser.run_traversals(player, batch, commit_records=commit_records)
    torch.cuda.synchronize()
    return time.perf_counter() - started


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.batch <= 0:
        parser.error("Batch must be positive")
    active = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits",
    ], text=True).splitlines()
    if any(pid.strip().isdigit() and int(pid.strip()) != os.getpid() for pid in active):
        parser.error("GPU is busy")

    torch.set_num_threads(2)
    trainer = DeepCFRPlusTrainer.load_checkpoint(args.checkpoint, device="cuda")
    traverser = GPUDeepCFRPlusTraverser(trainer)
    results = []
    for player in (0, 1):
        timed_run(traverser, player, args.batch, commit_records=False)
        cpu_rng = torch.get_rng_state()
        gpu_rng = torch.cuda.get_rng_state()
        without_records = timed_run(traverser, player, args.batch, commit_records=False)
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(gpu_rng)
        with_records = timed_run(traverser, player, args.batch, commit_records=True)
        model_events = []
        original_regret_values = trainer.regret_values_tensor

        def timed_regret_values(actor: int, features: torch.Tensor) -> torch.Tensor:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            values = original_regret_values(actor, features)
            end.record()
            model_events.append((start, end, int(features.shape[0])))
            return values

        trainer.regret_values_tensor = timed_regret_values
        detail = traverser.run_traversals(player, args.batch, profile=True,
                                          commit_records=False)
        trainer.regret_values_tensor = original_regret_values
        torch.cuda.synchronize()
        depths = detail.pop("depth_profile")
        detail.pop("root_values", None)
        results.append({
            "player": player,
            "batch": args.batch,
            "without_records_s": without_records,
            "with_records_s": with_records,
            "record_delta_s": with_records - without_records,
            "profile_forward_s": sum(row["forward_s"] for row in depths),
            "profile_backup_s": sum(row["backup_s"] for row in depths),
            "profile_model_s": sum(start.elapsed_time(end) for start, end, _ in model_events) / 1000,
            "profile_model_rows": sum(rows for _, _, rows in model_events),
            "profile_model_calls": len(model_events),
            "depths": depths,
            **detail,
        })
    report = {"checkpoint": str(args.checkpoint), "results": results}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
