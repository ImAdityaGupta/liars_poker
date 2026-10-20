#!/usr/bin/env python3
"""Fit a complete-return continuation and compare paired depth-two BR scores."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import json
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_fitted_return_action_conditioned import (
    ActionConditionedFittedReturnBRTrainer,
)
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.algo.br_limited_continuation import (
    ContinuationValueBatchedBestResponse,
)
from liars_poker.core import GameSpec
from liars_poker.serialization import load_policy, save_policy
from scripts.evaluate_cfr_plus_30_precise import atomic_json, evaluate_seat


_EVAL_TARGET = None
_EVAL_CONTINUATION = None
_EVAL_DEVICE = None
_EVAL_SOLVERS = None


def _init_eval_worker(target_path: str, continuation_path: str,
                      torch_threads: int, epsilon: float,
                      cache_size: int, device_name: str) -> None:
    global _EVAL_TARGET, _EVAL_CONTINUATION, _EVAL_DEVICE, _EVAL_SOLVERS
    torch.set_num_threads(torch_threads)
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA evaluation requested but unavailable")
    _EVAL_DEVICE = torch.device(device_name)
    _EVAL_TARGET, _ = load_policy(target_path)
    _EVAL_CONTINUATION, _ = load_policy(continuation_path)
    move_policy_to_device(_EVAL_TARGET, _EVAL_DEVICE)
    move_policy_to_device(_EVAL_CONTINUATION, _EVAL_DEVICE)
    _EVAL_SOLVERS = {
        "base": BatchedLimitedBestResponse(
            _EVAL_TARGET, depth=2, epsilon=epsilon, cache_size=cache_size,
        ),
        "leaf": ContinuationValueBatchedBestResponse(
            _EVAL_TARGET, _EVAL_CONTINUATION, depth=2,
            epsilon=epsilon, cache_size=cache_size,
        ),
    }


def _evaluate_arm_seat(task: dict) -> dict:
    arm = task["arm"]
    seat = task["seat"]
    shard = task["shard"]
    solver = _EVAL_SOLVERS[arm]
    output_dir = Path(task["output"])
    result_path = output_dir / "shards" / f"shard_{shard:03d}.{arm}_seat{seat}.npz"
    if result_path.is_file():
        return {"arm": arm, "seat": seat, "shard": shard, "cached": True}
    progress_path = output_dir / "progress" / f"{arm}_seat{seat}_shard{shard:03d}.json"
    started = time.monotonic()
    scores = evaluate_seat(
        solver, seat, shard, task["sweeps"], progress_path,
        total_seats=1,
    )
    result_path.parent.mkdir(parents=True, exist_ok=True)
    staged = result_path.with_suffix(result_path.suffix + ".tmp")
    with staged.open("wb") as handle:
        np.savez_compressed(
            handle, **{f"{arm}_seat{seat}": scores},
            shard=np.int64(shard), sweeps=np.int64(task["sweeps"]),
        )
    staged.replace(result_path)
    atomic_json(progress_path, {
        "arm": arm, "seat": seat, "shard": shard,
        "sweeps_completed": task["sweeps"],
        "sweeps_total": task["sweeps"], "complete": True,
        "shard_elapsed_s": time.monotonic() - started,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    })
    return {"arm": arm, "seat": seat, "shard": shard,
            "elapsed_s": time.monotonic() - started}


def move_policy_to_device(policy, device: torch.device) -> None:
    for model_name in ("model_p1", "model_p2"):
        model = getattr(policy, model_name, None)
        if model is not None:
            model.to(device)
    if hasattr(policy, "device"):
        policy.device = device
    if hasattr(policy, "action_encoder"):
        policy.action_features = policy.action_encoder.tensor(device)
        policy.eval()


def append_jsonl(path: Path, value: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True) + "\n")


def train(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("The continuation fit requires a CUDA GPU")
    device = torch.device("cuda")
    torch.set_num_threads(args.torch_threads)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    target, _ = load_policy(str(args.target.resolve()))
    move_policy_to_device(target, device)
    spec = target._require_rules().spec
    if spec != GameSpec(
        ranks=5,
        suits=4,
        hand_size=3,
        claim_kinds=("RankHigh", "Pair", "TwoPair", "Trips", "Quads"),
        suit_symmetry=True,
    ):
        raise ValueError(f"Unexpected policy spec: {spec}")

    settings = {
        "method": "action_conditioned_fitted_return",
        "target_policy": str(args.target.resolve()),
        "minutes": args.minutes,
        "state_hidden_sizes": [512, 512],
        "action_hidden_sizes": [128, 128],
        "embedding_dim": 256,
        "replay_capacity": 1_000_000,
        "batch_size": 4096,
        "learning_rate": 1e-3,
        "train_steps": 100,
        "warmup_transitions": 20_000,
        "epsilon_start": 1.0,
        "epsilon_end": 0.05,
        "epsilon_decay_decisions": 500_000,
        "episodes_per_role": args.episodes_per_role,
        "rollout_batch_size": args.rollout_batch_size,
        "seed": args.seed,
        "device": str(device),
    }
    (output / "manifest.json").write_text(
        json.dumps(settings, indent=2), encoding="utf-8"
    )
    trainer = ActionConditionedFittedReturnBRTrainer(
        spec,
        target,
        state_hidden_sizes=(512, 512),
        action_hidden_sizes=(128, 128),
        embedding_dim=256,
        device=device,
        replay_capacity=1_000_000,
        batch_size=4096,
        learning_rate=1e-3,
        train_steps=100,
        warmup_transitions=20_000,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay_decisions=500_000,
        rollouts_per_action=1,
        fused_optimizer=True,
        seed=args.seed,
    )

    started = time.monotonic()
    next_snapshot = 300.0
    while time.monotonic() - started < args.minutes * 60.0:
        iteration_started = time.monotonic()
        record = trainer.run_iteration(
            episodes_per_role=args.episodes_per_role,
            rollout_batch_size=args.rollout_batch_size,
        )
        elapsed = time.monotonic() - started
        record["elapsed_training_s"] = elapsed
        append_jsonl(output / "training.jsonl", record)
        print(
            f"[fit] iter={trainer.iteration} elapsed={elapsed / 60:.2f}m "
            f"iter_s={time.monotonic() - iteration_started:.2f}",
            flush=True,
        )
        if elapsed >= next_snapshot:
            label = f"{int(elapsed // 60):04d}m"
            save_policy(trainer.policy(), str(output / "snapshots" / label))
            next_snapshot += 300.0

    continuation = trainer.policy()
    save_policy(continuation, str(output / "continuation_policy"))
    summary = {
        "status": "complete",
        "iterations": trainer.iteration,
        "measured_training_s": time.monotonic() - started,
        "continuation_policy": str(output / "continuation_policy"),
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


def summarize(args: argparse.Namespace) -> None:
    output = args.output.resolve()
    first_by_arm = {"depth2_call_leaf": [], "depth2_fitted_leaf": []}
    second_by_arm = {"depth2_call_leaf": [], "depth2_fitted_leaf": []}
    for shard in range(args.shards):
        path = output / "shards" / f"shard_{shard:03d}.npz"
        if not path.is_file():
            raise FileNotFoundError(path)
        with np.load(path, allow_pickle=False) as rows:
            first_by_arm["depth2_call_leaf"].append(rows["base_seat0"])
            second_by_arm["depth2_call_leaf"].append(rows["base_seat1"])
            first_by_arm["depth2_fitted_leaf"].append(rows["leaf_seat0"])
            second_by_arm["depth2_fitted_leaf"].append(rows["leaf_seat1"])

    per_arm = {}
    paired_delta = []
    for arm in first_by_arm:
        first = np.concatenate(first_by_arm[arm])
        second = np.concatenate(second_by_arm[arm])
        total = first + second
        half_width = 1.96 * float(total.std(ddof=1)) / np.sqrt(len(total))
        per_arm[arm] = {
            "p_first": float(first.mean()),
            "p_second": float(second.mean()),
            "discovered_exploitability": float(total.mean() - 1.0),
            "half_width_95": half_width,
            "sweeps": len(total),
        }
    for shard in range(args.shards):
        with np.load(output / "shards" / f"shard_{shard:03d}.npz",
                     allow_pickle=False) as rows:
            base_total = rows["base_seat0"] + rows["base_seat1"]
            leaf_total = rows["leaf_seat0"] + rows["leaf_seat1"]
            paired_delta.extend((leaf_total - base_total).tolist())
    paired_delta = np.asarray(paired_delta, dtype=np.float64)
    delta = {
        "fitted_leaf_minus_call_leaf": float(paired_delta.mean()),
        "half_width_95": float(
            1.96 * paired_delta.std(ddof=1) / np.sqrt(len(paired_delta))
        ),
        "sweeps": int(len(paired_delta)),
    }
    result = {
        "status": "complete",
        "shards": args.shards,
        "sweeps_per_shard": args.sweeps,
        "exact_best_response_reference": 0.017200,
        "arms": per_arm,
        "paired_difference": delta,
    }
    (output / "summary.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2), flush=True)


def evaluate(args: argparse.Namespace) -> None:
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA evaluation requested but unavailable")
    output = args.output.resolve()
    shard_dir = output / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    tasks = [
        {
            "arm": arm, "seat": seat, "shard": shard,
            "sweeps": args.sweeps, "epsilon": args.epsilon,
            "cache_size": args.cache_size, "output": str(output),
        }
        for shard in range(args.shards)
        for arm in ("base", "leaf")
        for seat in (0, 1)
    ]
    progress_dir = output / "progress"
    progress_dir.mkdir(parents=True, exist_ok=True)
    ctx = multiprocessing.get_context("spawn")
    started = time.monotonic()
    with ProcessPoolExecutor(
        max_workers=min(args.workers, len(tasks)),
        mp_context=ctx,
        initializer=_init_eval_worker,
        initargs=(str(args.target.resolve()), str(args.continuation.resolve()),
                  args.torch_threads, args.epsilon, args.cache_size,
                  args.device),
    ) as pool:
        pending = {pool.submit(_evaluate_arm_seat, task): task for task in tasks}
        seen = {}
        while pending:
            done, _ = wait(pending, timeout=5.0, return_when=FIRST_COMPLETED)
            for progress_path in progress_dir.glob("*.json"):
                try:
                    progress = json.loads(progress_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                key = (progress.get("shard"), progress.get("sweeps_completed"),
                       progress.get("complete"))
                if seen.get(progress_path) != key:
                    seen[progress_path] = key
                    remaining = progress.get("estimated_remaining_s")
                    eta_text = (f" eta={remaining:.1f}s"
                                if remaining is not None else "")
                    arm = progress.get("arm") or progress_path.stem.split("_seat", 1)[0]
                    print(
                        f"[progress] arm={arm} "
                        f"seat={progress.get('seat', '?')} "
                        f"shard={progress.get('shard', '?') + 1}/{args.shards} "
                        f"sweeps={progress.get('sweeps_completed', 0)}/"
                        f"{progress.get('sweeps_total', args.sweeps)} "
                        f"elapsed={progress.get('elapsed_s', 0):.1f}s "
                        f"worker_elapsed={time.monotonic() - started:.1f}s"
                        f"{eta_text}",
                        flush=True,
                    )
            for future in done:
                task = pending.pop(future)
                result = future.result()
                print(f"[worker_done] {result}", flush=True)

    for shard in range(args.shards):
        shard_path = shard_dir / f"shard_{shard:03d}.npz"
        if shard_path.exists():
            continue
        values = {}
        for arm in ("base", "leaf"):
            for seat in (0, 1):
                part = shard_dir / f"shard_{shard:03d}.{arm}_seat{seat}.npz"
                with np.load(part, allow_pickle=False) as saved:
                    values[f"{arm}_seat{seat}"] = saved[f"{arm}_seat{seat}"]
        staged = shard_path.with_suffix(".npz.tmp")
        with staged.open("wb") as handle:
            np.savez_compressed(handle, **values, shard=np.int64(shard),
                                sweeps=np.int64(args.sweeps))
        staged.replace(shard_path)
        print(f"[eval] shard={shard + 1}/{args.shards} combined", flush=True)
    summarize(args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    fit_parser = subparsers.add_parser("train")
    fit_parser.add_argument("--target", type=Path, required=True)
    fit_parser.add_argument("--output", type=Path, required=True)
    fit_parser.add_argument("--minutes", type=float, default=15.0)
    fit_parser.add_argument("--episodes-per-role", type=int, default=4096)
    fit_parser.add_argument("--rollout-batch-size", type=int, default=1024)
    fit_parser.add_argument("--seed", type=int, default=17)
    fit_parser.add_argument("--torch-threads", type=int, default=4)
    fit_parser.set_defaults(function=train)

    eval_parser = subparsers.add_parser("evaluate")
    eval_parser.add_argument("--target", type=Path, required=True)
    eval_parser.add_argument("--continuation", type=Path, required=True)
    eval_parser.add_argument("--output", type=Path, required=True)
    eval_parser.add_argument("--shards", type=int, default=30)
    eval_parser.add_argument("--sweeps", type=int, default=58)
    eval_parser.add_argument("--epsilon", type=float, default=1e-4)
    eval_parser.add_argument("--cache-size", type=int, default=300_000)
    eval_parser.add_argument("--torch-threads", type=int, default=4)
    eval_parser.add_argument("--workers", type=int, default=8)
    eval_parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    eval_parser.set_defaults(function=evaluate)

    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
