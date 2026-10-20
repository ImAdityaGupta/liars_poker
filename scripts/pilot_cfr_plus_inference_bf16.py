#!/usr/bin/env python3
"""Paired 18-claim CFR+ pilot with FP32 fitting and optional BF16 inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.core import GameSpec
from liars_poker.serialization import save_policy


SPEC = GameSpec(
    ranks=4, suits=4, hand_size=2,
    claim_kinds=("RankHigh", "Pair", "TwoPair", "Trips"),
    suit_symmetry=True,
)


def run_arm(output: Path, mode: str, iterations: int, roots: int) -> dict:
    trainer = DeepCFRPlusTrainer(
        SPEC, device="cuda", seed=17,
        regret_hidden_sizes=(512, 512), strategy_hidden_sizes=(512, 512),
        learning_rate=1e-3, batch_size=1024, regret_batch_size=1024,
        regret_train_steps=24, strategy_train_steps=6,
        regret_buffer_capacity=250_000, strategy_buffer_capacity=500_000,
        regret_target_mode="aggregate_then_clip",
        regret_accumulation_mode="cumulative",
        regret_increment_reach_mode="none", regret_positive_weight=0.0,
        strategy_weighting="linear", traversal_backend="gpu_native",
        traversal_batch_size=256, device_replay=True,
        strategy_replay_device="cpu", fused_optimizer=True,
        validation_fraction=0.0, amp_dtype=None,
        inference_amp_dtype="bfloat16" if mode == "bf16_inference" else None,
    )
    started = time.perf_counter()
    for iteration in range(iterations):
        trainer.run_iteration(traversals_per_player=roots)
        if (iteration + 1) % 20 == 0:
            print(f"{mode}: iteration={iteration + 1} elapsed_s={time.perf_counter() - started:.1f}", flush=True)
    training_s = time.perf_counter() - started
    policy_dir = output / mode / "average_policy"
    policy_dir.parent.mkdir(parents=True, exist_ok=True)
    save_policy(trainer.average_policy(), str(policy_dir))
    del trainer
    torch.cuda.empty_cache()
    result = subprocess.check_output(
        [sys.executable, str(ROOT / "scripts/evaluate_cfr_plus_18_fit_snapshot.py"),
         str(policy_dir)], cwd=ROOT, text=True,
    )
    exact = json.loads(result.strip().splitlines()[-1])
    return {
        "mode": mode, "iterations": iterations, "roots_per_player": roots,
        "training_s": training_s, "exact_exploitability": exact["exploitability"],
        "policy_dir": str(policy_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--roots", type=int, default=1024)
    args = parser.parse_args()
    if args.iterations <= 0 or args.roots <= 0:
        parser.error("Iterations and roots must be positive")
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    results = [run_arm(args.output, mode, args.iterations, args.roots)
               for mode in ("fp32", "bf16_inference")]
    (args.output / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
