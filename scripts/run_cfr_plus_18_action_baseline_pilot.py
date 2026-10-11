#!/usr/bin/env python3
"""Compare zero and dealt-hand-call baselines with sampled traverser claims."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.policies.neural_regret import NeuralRegretMatchingPolicy
from liars_poker.serialization import save_policy
from scripts.run_cfr_plus_18_neural_o4_cpu import (
    append_jsonl, atomic_json, fit_one, freeze_input, utc,
)
from scripts.run_cfr_plus_18_tabular_discount import SPEC


def make_trainer(arm: str, seed: int, batch: int, smoke_test: bool) -> DeepCFRPlusTrainer:
    full_expansion = arm in {"full", "B"}
    trainer = DeepCFRPlusTrainer(
        SPEC, device="cuda", seed=seed,
        regret_hidden_sizes=(512, 512), strategy_hidden_sizes=(256, 256),
        learning_rate=1e-3, batch_size=1024,
        regret_train_steps=24, strategy_train_steps=6,
        regret_buffer_capacity=1_000_000,
        strategy_buffer_capacity=8_000_000,
        regret_target_mode="aggregate_then_clip",
        regret_accumulation_mode="cumulative",
        regret_increment_reach_mode="none",
        regret_positive_weight=0.0,
        strategy_weighting="linear",
        traversal_backend="gpu_native",
        traversal_batch_size=batch,
        traverser_action_sample_count=None if full_expansion else 4,
        traverser_action_priority_count=0 if full_expansion else 2,
        traverser_action_sample_mode="random",
        traverser_action_baseline="call" if arm == "call" else "none",
        device_replay=True,
        opponent_action_mode="top_one_plus_tail" if arm in {"B", "D"} else "sample_one",
        strategy_replay_device="cpu",
        fused_optimizer=True,
        validation_fraction=0.0,
        call_averaging=False,
    )
    if smoke_test:
        trainer.regret_train_steps = 1
        trainer.strategy_train_steps = 1
        trainer.batch_size = trainer.regret_batch_size = 32
        trainer.traversal_batch_size = 4
    return trainer


def exact_evaluation(policy_dir: Path) -> dict:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/evaluate_cfr_plus_18_fit_snapshot.py"), str(policy_dir)],
        cwd=ROOT, env=env, text=True, capture_output=True, timeout=900,
    )
    if result.returncode:
        raise RuntimeError(f"Exact evaluation failed: {result.stderr[-2000:]}")
    return json.loads(result.stdout.splitlines()[-1])


def save_checkpoint(trainer: DeepCFRPlusTrainer, run: Path, progress: dict) -> None:
    checkpoint = run / "latest_checkpoint.pt"
    staged = run / "latest_checkpoint.pt.tmp"
    state = trainer.checkpoint_dict()
    state["experiment_progress"] = progress
    torch.save(state, staged)
    os.replace(staged, checkpoint)
    atomic_json(run / "progress.json", progress)


def publish_snapshot(trainer: DeepCFRPlusTrainer, run: Path, progress: dict,
                     label: str, fit_steps: int, fit_batch: int,
                     smoke_test: bool) -> None:
    directory = run / "snapshots" / label
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "COMPLETE.json").exists():
        return
    current_dir = directory / "current_policy"
    if not current_dir.exists():
        current = NeuralRegretMatchingPolicy.from_models(
            trainer.spec, trainer.regret_nets,
            hidden_sizes=trainer.regret_hidden_sizes, device="cpu",
        )
        save_policy(current, str(current_dir))
    scores = {"current": exact_evaluation(current_dir)}
    fit_input = directory / "FIT_INPUT.pt"
    if not (directory / "READY.json").exists():
        freeze_input(trainer, fit_input, progress)
        fit_one(fit_input, 10 if smoke_test else fit_steps,
                32 if smoke_test else fit_batch, 2, device="cuda")
    scores["average_refit"] = exact_evaluation(directory / "average_policy")
    atomic_json(directory / "COMPLETE.json", {
        "arm": run.name, "label": label, "iteration": trainer.iteration,
        "measured_training_min": progress["measured_training_s"] / 60,
        "fit_steps_per_player": 10 if smoke_test else fit_steps,
        "scores": scores, "utc": utc(),
    })
    print(f"[exact] {run.name} {label} current={scores['current']['exploitability']:.6g} "
          f"average={scores['average_refit']['exploitability']:.6g}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--arm", choices=("none", "call", "full", "B", "D", "learned", "control_resume"),
        required=True,
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--minutes", type=float, default=20.0)
    parser.add_argument("--snapshot-minutes", type=float, default=10.0)
    parser.add_argument("--roots", type=int, default=512)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--fit-steps", type=int, default=2000)
    parser.add_argument("--fit-batch", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--fork-checkpoint", type=Path)
    parser.add_argument("--baseline-model", type=Path)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if (args.minutes <= 0 or args.snapshot_minutes <= 0 or
            min(args.roots, args.batch, args.fit_steps, args.fit_batch) <= 0):
        parser.error("Minutes, snapshot interval, roots, batch and fit parameters must be positive")
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    if args.arm in {"learned", "control_resume"} and args.fork_checkpoint is None:
        parser.error("Continuation arms require --fork-checkpoint")
    if args.arm == "learned" and args.baseline_model is None:
        parser.error("The learned arm requires --baseline-model")
    torch.set_num_threads(2)
    run = args.output_root.resolve() / args.arm
    run.mkdir(parents=True, exist_ok=True)
    manifest = {
        "arm": args.arm, "seed": args.seed, "roots": args.roots,
        "traversal_batch": args.batch, "minutes": args.minutes,
        "snapshot_minutes": args.snapshot_minutes,
        "fit_steps": args.fit_steps, "fit_batch": args.fit_batch,
        "smoke_test": args.smoke_test, "spec": SPEC.to_json(),
        "own_claim_sample_count": None if args.arm in {"full", "B"} else 4,
        "own_claim_priority_count": 0 if args.arm in {"full", "B"} else 2,
        "opponent_action_sampling": (
            "top one plus conditional tail" if args.arm in {"B", "D"}
            else "one action from conditional policy"
        ),
        "call_averaging": False,
        "fork_checkpoint": str(args.fork_checkpoint.resolve()) if args.fork_checkpoint else None,
        "baseline_model": str(args.baseline_model.resolve()) if args.baseline_model else None,
    }
    manifest_path = run / "manifest.json"
    checkpoint = run / "latest_checkpoint.pt"
    if checkpoint.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Manifest mismatch on resume")
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        progress = state["experiment_progress"]
        trainer = DeepCFRPlusTrainer.load_checkpoint(checkpoint, device="cuda")
        if trainer.iteration != progress["iteration"]:
            raise ValueError("Checkpoint iteration mismatch")
    elif args.fork_checkpoint is not None:
        if manifest_path.exists():
            raise RuntimeError("Manifest exists without checkpoint; use a new output root")
        state = torch.load(args.fork_checkpoint, map_location="cpu", weights_only=False)
        progress = dict(state["experiment_progress"])
        trainer = DeepCFRPlusTrainer.load_checkpoint(args.fork_checkpoint, device="cuda")
        if args.arm == "learned":
            trainer.traverser_action_baseline = "learned"
            trainer.action_value_model_path = str(args.baseline_model.resolve())
        trainer._gpu_traverser = None
        atomic_json(manifest_path, manifest)
    else:
        if manifest_path.exists():
            raise RuntimeError("Manifest exists without checkpoint; use a new output root")
        trainer = make_trainer(args.arm, args.seed, args.batch, args.smoke_test)
        progress = {"iteration": 0, "measured_training_s": 0.0,
                    "next_snapshot_s": 60 * args.snapshot_minutes}
        atomic_json(manifest_path, manifest)
    target_s = 60 * args.minutes
    last_print = -1
    while progress["measured_training_s"] < target_s:
        if (args.output_root / "PAUSE").exists():
            break
        iteration = trainer.iteration + 1
        lr = max(1e-4, 1e-3 * min(1.0, 1000 / iteration))
        trainer.regret_fit_schedule = "constant"
        trainer.regret_fit_learning_rate = lr
        for optimizer in trainer.regret_optimizers:
            for group in optimizer.param_groups:
                group["lr"] = lr
        roots = ((4, 8) if args.smoke_test else
                 (max(1, int(round(0.6 * args.roots))), 3 * args.roots))
        started = time.perf_counter()
        row = trainer.run_iteration(traversals_per_player=roots)
        elapsed = time.perf_counter() - started
        if not np.isfinite(row["regret_loss"]).all():
            raise FloatingPointError("Non-finite regret loss")
        progress["measured_training_s"] += elapsed
        progress["iteration"] = trainer.iteration
        minute = int(progress["measured_training_s"] / 60)
        if minute > last_print or args.smoke_test:
            last_print = minute
            append_jsonl(run / "training.jsonl", {
                "arm": args.arm, "iteration": trainer.iteration,
                "measured_training_min": progress["measured_training_s"] / 60,
                "iteration_s": elapsed, "regret_lr": lr, "roots": roots,
                "regret_loss": row["regret_loss"],
                "action_sampling": row["action_sampling"],
                "timing": row["timing"], "utc": utc(),
            })
            print(f"[train] {args.arm} {minute}m iter={trainer.iteration} "
                  f"iteration_s={elapsed:.3f} ess={row['action_sampling']['regret_weight_ess_fraction']:.3f}",
                  flush=True)
        if progress["measured_training_s"] >= progress["next_snapshot_s"]:
            label = f"{int(round(progress['next_snapshot_s'] / 60)):04d}m"
            while progress["next_snapshot_s"] <= progress["measured_training_s"]:
                progress["next_snapshot_s"] += 60 * args.snapshot_minutes
            save_checkpoint(trainer, run, progress)
            publish_snapshot(trainer, run, progress, label, args.fit_steps,
                             args.fit_batch, args.smoke_test)
        if args.smoke_test:
            break
    save_checkpoint(trainer, run, progress)
    if args.smoke_test or progress["measured_training_s"] >= target_s:
        label = ("0000m" if args.smoke_test else
                 f"{int(round(progress['measured_training_s'] / 60)):04d}m")
        publish_snapshot(trainer, run, progress, label, args.fit_steps,
                         args.fit_batch, args.smoke_test)
    atomic_json(run / "summary.json", {
        "arm": args.arm, "iteration": trainer.iteration,
        "measured_training_min": progress["measured_training_s"] / 60,
        "status": "complete" if progress["measured_training_s"] >= target_s else "paused",
        "utc": utc(),
    })


if __name__ == "__main__":
    main()
