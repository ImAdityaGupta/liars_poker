#!/usr/bin/env python3
"""Operational 30-claim traversal pilot; not an exploitability experiment."""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.env import rules_for_spec
from scripts.run_cfr_plus_30_5090 import SPEC, make_trainer


def make_zero_baseline(path: Path) -> None:
    claim_count = len(rules_for_spec(SPEC).claims)
    input_dim = 2 * SPEC.ranks + claim_count
    action_dim = claim_count + 1
    model = torch.nn.Sequential(
        torch.nn.Linear(input_dim, 256), torch.nn.ReLU(),
        torch.nn.Linear(256, 256), torch.nn.ReLU(),
        torch.nn.Linear(256, action_dim),
    )
    for parameter in model.parameters():
        parameter.data.zero_()
    torch.save({"state_dict": model.state_dict(), "input_dim": input_dim,
                "action_dim": action_dim}, path)


def run_arm(mode: str, args: argparse.Namespace, baseline_path: Path) -> dict:
    config = {
        "seed": 17, "regret_batch_size": 4096,
        "regret_train_steps": 24, "strategy_train_steps": 6,
        "regret_buffer_capacity": 2_000_000,
        "strategy_buffer_capacity": 8_000_000,
        "traversal_batch_size": args.batch,
    }
    torch.cuda.reset_peak_memory_stats()
    trainer = make_trainer(config)
    if mode != "full":
        trainer.traverser_action_sample_schedule = args.schedule
        trainer.traverser_action_priority_count = args.priority_count
        trainer.traverser_action_sample_mode = "random"
    if mode == "zero_model":
        trainer.traverser_action_baseline = "learned"
        trainer.action_value_model_path = str(baseline_path)
    iterations = []
    for iteration in range(args.iterations):
        started = time.perf_counter()
        result = trainer.run_iteration(traversals_per_player=(args.roots, args.roots))
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        if not all(torch.isfinite(torch.tensor(result[key])).all().item()
                   for key in ("regret_loss", "strategy_loss")):
            raise RuntimeError(f"Non-finite loss in {mode}")
        entry = {
            "iteration": iteration + 1, "seconds": elapsed,
            "timing": result["timing"],
            "new_regret_records": result["new_regret_records"],
            "new_strategy_records": result["new_strategy_records"],
            "action_sampling": result["action_sampling"],
        }
        iterations.append(entry)
        print(json.dumps({"arm": mode, **entry}), flush=True)
    checkpoint_path = None
    if mode == "sampled":
        checkpoint_path = args.output.parent / "sampled_checkpoint.pt"
        torch.save(trainer.checkpoint_dict(), checkpoint_path)
        restored = DeepCFRPlusTrainer.load_checkpoint(checkpoint_path, device="cuda")
        if restored.iteration != trainer.iteration:
            raise RuntimeError("Checkpoint did not restore iteration")
        del restored
    report = {
        "arm": mode, "iterations": iterations,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "checkpoint_path": str(checkpoint_path) if checkpoint_path else None,
        "note": "The zero model measures learned-baseline inference overhead only; it is not trained or refreshed.",
    }
    del trainer
    gc.collect()
    torch.cuda.empty_cache()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--roots", type=int, default=128)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--schedule", type=int, nargs="+", default=[20, 10, 6])
    parser.add_argument("--priority-count", type=int, default=2)
    args = parser.parse_args()
    if min(args.roots, args.batch, args.iterations, *args.schedule) <= 0:
        parser.error("roots, batch, iterations, and schedule entries must be positive")
    if args.priority_count < 0 or args.priority_count >= min(args.schedule):
        parser.error("priority count must be nonnegative and leave a random slot")
    if not torch.cuda.is_available():
        parser.error("CUDA GPU is required")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    baseline_path = args.output.parent / "zero_action_value_model.pt"
    make_zero_baseline(baseline_path)
    report = {
        "spec": json.loads(SPEC.to_json()),
        "roots_per_player": args.roots,
        "traversal_batch_size": args.batch,
        "sample_schedule": args.schedule,
        "priority_count": args.priority_count,
        "arms": [],
    }
    for mode in ("full", "sampled", "zero_model"):
        report["arms"].append(run_arm(mode, args, baseline_path))
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved: {args.output}", flush=True)


if __name__ == "__main__":
    main()
