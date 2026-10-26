#!/usr/bin/env python3
"""Resumable 18-claim C/F/O/P neural CFR+ ablations and exact evaluation."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.algo.regret_lr_controller import AdaptiveRegretLRController
from liars_poker.policies.neural_regret import NeuralRegretMatchingPolicy
from liars_poker.serialization import save_policy
from scripts.run_cfr_plus_18_neural_o4_cpu import (
    append_jsonl, atomic_json, fit_one, freeze_input, utc,
)
from scripts.run_cfr_plus_18_tabular_discount import SPEC

ADAPTIVE_ARM = "O_inverse_P_adaptive"
ARMS = ("C", "F", "O", "P", "C_plus_lo", "C_plus_hi", "O_sqrt", "O_inverse", "O_inverse_P", ADAPTIVE_ARM)
TOTAL_ITERATIONS = 20_000
SNAPSHOT_EVERY = 500
SHM_ROOT = Path(os.environ.get("RECIPE_SHM_ROOT", "/dev/shm/claim_neural_recipe"))


@contextmanager
def locked(root: Path, name: str):
    root.mkdir(parents=True, exist_ok=True)
    with (root / name).open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            handle.write(b"0")
            handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def roots(iteration: int, arm: str) -> tuple[int, int]:
    k = int(round((512 + (16_384 - 512) * min(iteration, TOTAL_ITERATIONS) /
                   TOTAL_ITERATIONS) / 64)) * 64
    if arm in ("P", "O_inverse_P", ADAPTIVE_ARM):
        return max(64, int(round(0.6 * k / 64)) * 64), 3 * k
    return k, k


def scheduled_regret_lr(iteration: int, schedule: str) -> float:
    if schedule == "inverse_sqrt":
        return 1e-3 * min(1.0, math.sqrt(1_000 / iteration))
    if schedule == "inverse":
        return max(1e-4, 1e-3 * min(1.0, 1_000 / iteration))
    raise ValueError(f"Unknown regret schedule: {schedule}")


def make_trainer(arm: str, *, device: str = "cuda",
                 regret_capacity: int = 1_000_000,
                 strategy_capacity: int = 8_000_000,
                 traversal_batch_size: int = 512,
                 track_regret_fit_metrics: bool = False,
                 allow_exact: bool = False) -> DeepCFRPlusTrainer:
    return DeepCFRPlusTrainer(
        replace(SPEC, allow_exact=allow_exact), device=device, seed=17,
        regret_hidden_sizes=(512, 512), strategy_hidden_sizes=(256, 256),
        learning_rate=1e-3, batch_size=1024,
        regret_train_steps=24, strategy_train_steps=6,
        regret_buffer_capacity=regret_capacity,
        strategy_buffer_capacity=strategy_capacity,
        regret_target_mode="aggregate_then_clip",
        regret_accumulation_mode="cumulative",
        regret_increment_reach_mode="none",
        track_regret_fit_metrics=track_regret_fit_metrics,
        regret_positive_weight=0.0, strategy_weighting="linear",
        traversal_backend="gpu_native", traversal_batch_size=traversal_batch_size,
        device_replay=True, strategy_replay_device="cpu",
        fused_optimizer=device == "cuda", validation_fraction=0.0,
        claim_probability_features=arm == "F",
        call_averaging=arm in ("O", "O_sqrt", "O_inverse", "O_inverse_P", ADAPTIVE_ARM),
    )


def target_noise(records: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]) -> dict:
    result = {}
    for player in (0, 1):
        own = [part for pid, *part in records if pid == player]
        if not own:
            continue
        features = torch.cat([item[0] for item in own])
        values = torch.cat([item[1] for item in own])
        masks = torch.cat([item[2] for item in own]).float()
        _, inverse, counts = torch.unique(features, dim=0,
                                           return_inverse=True, return_counts=True)
        n = len(counts)
        totals = torch.zeros((n, values.shape[1])).index_add_(0, inverse, values)
        squares = torch.zeros_like(totals).index_add_(0, inverse, values.square())
        legal = torch.zeros_like(totals).index_add_(0, inverse, masks) > 0
        mean = totals / counts[:, None]
        variance = ((squares / counts[:, None] - mean.square()).clamp_min(0) * legal
                    ).sum(dim=1) / legal.sum(dim=1).clamp_min(1)
        bins = {}
        for label, lower, upper in (("2", 2, 2), ("3-5", 3, 5),
                                    ("6-10", 6, 10), ("11+", 11, None)):
            chosen = (counts >= lower) & ((counts <= upper) if upper else True)
            bins[label] = {"infosets": int(chosen.sum()),
                           "visits": int(counts[chosen].sum()),
                           "mean_variance": (float((variance[chosen] * counts[chosen]).sum()
                                                   / counts[chosen].sum())
                                             if chosen.any() else None)}
        result[f"player_{player+1}"] = bins
    return result


def checkpoint(trainer: DeepCFRPlusTrainer, run: Path, progress: dict) -> None:
    final = run / "latest_checkpoint.pt"
    lock_root = Path(os.environ.get("RECIPE_SHARED_LOCK_ROOT", run.parent))
    with locked(lock_root, ".checkpoint.lock"):
        previous = final.stat().st_size if final.exists() else 0
        # A full checkpoint is about 3 GiB. During an atomic rewrite both
        # copies coexist; preserve 2 GiB beyond the staged copy.
        if shutil.disk_usage(run).free < max(previous, 3 * 1024**3) + 2 * 1024**3:
            raise OSError(f"Insufficient free disk for checkpoint: {run}")
        state = trainer.checkpoint_dict()
        state["experiment_progress"] = dict(progress)
        stage = run / "latest_checkpoint.pt.tmp"
        try:
            torch.save(state, stage)
            os.replace(stage, final)
        finally:
            stage.unlink(missing_ok=True)
        atomic_json(run / "state.json", progress)


def policy_snapshot(trainer: DeepCFRPlusTrainer, run: Path, progress: dict) -> Path:
    label = f"{trainer.iteration:05d}"
    directory = run / "policy_snapshots" / label
    directory.mkdir(parents=True, exist_ok=True)
    for kind in ("online", "current"):
        ready = directory / f"{kind.upper()}_READY.json"
        if ready.exists():
            continue
        policy = (trainer.average_policy() if kind == "online" else
                  NeuralRegretMatchingPolicy.from_models(
                      trainer.spec, trainer.regret_nets,
                      hidden_sizes=trainer.regret_hidden_sizes, device="cpu",
                      claim_probability_features=trainer.encoder.claim_probability_features))
        final = directory / f"{kind}_policy"
        staged = directory / f"{kind}_policy.tmp"
        if staged.exists():
            shutil.rmtree(staged)
        if not final.exists():
            save_policy(policy, str(staged))
            os.replace(staged, final)
        atomic_json(ready, {"snapshot": label, "policy_kind": kind,
                            "iteration": trainer.iteration,
                            "measured_training_min": progress["training_s"] / 60,
                            "policy_dir": str(final), "utc": utc()})
    return directory


def finish_snapshot(trainer: DeepCFRPlusTrainer, run: Path, progress: dict,
                    async_o4: bool = False) -> None:
    directory = policy_snapshot(trainer, run, progress)
    ready = directory / "READY.json"
    if ready.exists():
        return
    link = directory / "FIT_INPUT.pt"
    backing = SHM_ROOT / run.parent.name / run.name / directory.name / "input.pt"
    if link.is_symlink() and not link.exists():
        link.unlink()  # /dev/shm does not survive a VM reboot
    if not link.exists():
        if os.name == "nt":  # local smoke runs have no /dev/shm
            stage = link.with_suffix(".tmp")
            freeze_input(trainer, stage, {"measured_training_s": progress["training_s"]})
            os.replace(stage, link)
        else:
            backing.parent.mkdir(parents=True, exist_ok=True)
            stage = backing.with_suffix(".tmp")
            freeze_input(trainer, stage, {"measured_training_s": progress["training_s"]})
            os.replace(stage, backing)
            link.symlink_to(backing)
    if async_o4:
        return
    # One O4 process at a time keeps the transient GPU peak bounded.
    lock_root = Path(os.environ.get("RECIPE_SHARED_LOCK_ROOT", run.parent))
    with locked(lock_root, ".fit.lock"):
        fit_env = os.environ.copy()
        fit_env["RECIPE_DEVICE"] = os.environ.get(
            "RECIPE_FIT_DEVICE", os.environ.get("RECIPE_DEVICE", "cuda")
        )
        result = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "fit-one",
             "--input", str(link)], cwd=ROOT, check=False,
            env=fit_env,
        )
        if result.returncode:
            raise RuntimeError(f"O4 fit failed for {link}: {result.returncode}")


def train(args: argparse.Namespace) -> None:
    torch.set_num_threads(2)
    allow_exact = getattr(args, "allow_exact", False)
    spec = replace(SPEC, allow_exact=allow_exact)
    run = args.output_root / args.arm
    run.mkdir(parents=True, exist_ok=True)
    manifest = run / "manifest.json"
    expected = {"arm": args.arm, "seed": 17, "total_iterations": args.iterations,
                "snapshot_every": args.snapshot_every, "recipe_version": 1,
                "smoke_test": args.smoke_test}
    if allow_exact:
        expected["allow_exact"] = True
    if args.track_regret_fit_metrics or args.regret_controller:
        expected["track_regret_fit_metrics"] = args.track_regret_fit_metrics
        expected["regret_controller"] = args.regret_controller
    if args.regret_schedule != "none":
        expected["regret_schedule"] = args.regret_schedule
    if args.arm in ("O_inverse_P", ADAPTIVE_ARM):
        expected["traversal_batch_size"] = args.traversal_batch_size
    if args.resume_from is not None:
        expected.update({"source_checkpoint": str(args.resume_from.resolve()),
                         "regret_lr": args.regret_lr})
    ckpt = run / "latest_checkpoint.pt"
    controller = AdaptiveRegretLRController() if args.regret_controller else None
    if args.resume_from is not None and not ckpt.exists() and not manifest.exists():
        source = args.resume_from.resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        os.link(source, ckpt)  # copy-on-write at the first rolling checkpoint
        atomic_json(manifest, {**expected, "created_utc": utc()})
    if ckpt.exists():
        saved_manifest = json.loads(manifest.read_text())
        if (saved_manifest.get("allow_exact", False) != allow_exact
                or any(saved_manifest.get(k) != v for k, v in expected.items())):
            raise ValueError(f"Manifest mismatch: {run}")
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        progress = state["experiment_progress"]
        del state
        if controller is not None:
            controller = AdaptiveRegretLRController.from_state_dict(progress["regret_lr_controller"])
        trainer = DeepCFRPlusTrainer.load_checkpoint(
            ckpt, device=os.environ.get("RECIPE_DEVICE", "cuda"))
        if trainer.spec != spec:
            raise ValueError("Checkpoint game differs from requested spec; start a fresh 18e run")
        if trainer.iteration != progress["iteration"]:
            raise ValueError("Checkpoint progress disagrees with trainer")
        expected_batch = 4 if args.smoke_test else args.traversal_batch_size
        if args.arm in ("O_inverse_P", ADAPTIVE_ARM) and trainer.traversal_batch_size != expected_batch:
            raise ValueError("Traversal batch size disagrees with checkpoint")
        if args.resume_from is not None and ckpt.samefile(args.resume_from):
            if trainer.iteration != TOTAL_ITERATIONS:
                raise ValueError("C continuation source must be at iteration 20,000")
            # The source's pending snapshot was already finished in arm C.
            progress = {**progress, "pending": False}
    else:
        if manifest.exists():
            raise RuntimeError(f"Manifest without checkpoint: {run}")
        trainer = make_trainer(
            args.arm, device=os.environ.get("RECIPE_DEVICE", "cuda"),
            regret_capacity=int(os.environ.get("RECIPE_REGRET_CAPACITY", "1000000")),
            strategy_capacity=int(os.environ.get("RECIPE_STRATEGY_CAPACITY", "8000000")),
            traversal_batch_size=args.traversal_batch_size if args.arm in ("O_inverse_P", ADAPTIVE_ARM) else 512,
            track_regret_fit_metrics=args.track_regret_fit_metrics,
            allow_exact=allow_exact)
        if args.smoke_test:
            trainer.regret_train_steps = 1
            trainer.strategy_train_steps = 1
            trainer.batch_size = trainer.regret_batch_size = 32
            trainer.traversal_batch_size = 4
        progress = {"iteration": 0, "training_s": 0.0, "pending": False}
        if controller is not None:
            progress["regret_lr_controller"] = controller.state_dict()
        atomic_json(manifest, {**expected, "created_utc": utc()})
        checkpoint(trainer, run, progress)
    if args.regret_lr is not None:
        trainer.regret_fit_schedule = "constant"
        trainer.regret_fit_learning_rate = args.regret_lr
        for optimizer in trainer.regret_optimizers:
            for group in optimizer.param_groups:
                group["lr"] = args.regret_lr
    if progress["pending"]:
        finish_snapshot(trainer, run, progress, async_o4=args.async_o4)
        progress["pending"] = False
    stop = [False]
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.__setitem__(0, True))
    while trainer.iteration < args.iterations and not stop[0] and not (args.output_root / "PAUSE").exists():
        if controller is not None:
            trainer.regret_fit_schedule = "constant"
            trainer.regret_fit_learning_rate = None
            for optimizer, rate in zip(trainer.regret_optimizers, controller.learning_rates):
                for group in optimizer.param_groups:
                    group["lr"] = rate
        if args.regret_schedule != "none":
            regret_lr = scheduled_regret_lr(trainer.iteration + 1, args.regret_schedule)
            trainer.regret_fit_schedule = "constant"
            trainer.regret_fit_learning_rate = regret_lr
            for optimizer in trainer.regret_optimizers:
                for group in optimizer.param_groups:
                    group["lr"] = regret_lr
        counts = ((4, 8) if args.arm in ("P", "O_inverse_P", ADAPTIVE_ARM) else (4, 4)) if args.smoke_test else roots(trainer.iteration, args.arm)
        measure_noise = args.arm in ("C", "O") and (trainer.iteration + 1) % args.snapshot_every == 0
        trainer._noise_records = [] if measure_noise else None
        start = time.perf_counter()
        row = trainer.run_iteration(traversals_per_player=counts)
        elapsed = time.perf_counter() - start
        rates_used = [optimizer.param_groups[0]["lr"] for optimizer in trainer.regret_optimizers]
        if controller is not None:
            controller.observe(row["regret_fit_metrics"])
            progress["regret_lr_controller"] = controller.state_dict()
        noise = target_noise(trainer._noise_records) if measure_noise else None
        trainer._noise_records = None
        progress["iteration"] = trainer.iteration
        progress["training_s"] += elapsed
        append_jsonl(run / "training.jsonl", {
            "utc": utc(), "arm": args.arm, "iteration": trainer.iteration,
            "measured_training_min": progress["training_s"] / 60,
            "iteration_s": elapsed, "roots": counts,
            "regret_records": row["new_regret_records"],
            "visited_infosets": row["visited_infosets"],
            "regret_rows_per_infoset": [
                (n / d if d else None) for n, d in zip(
                    row["new_regret_records"], row["visited_infosets"])],
            "regret_buffer_sizes": row["regret_buffer_sizes"],
            "strategy_records": row["new_strategy_records"],
            "strategy_records_seen": [b.seen for b in trainer.strategy_buffers],
            "strategy_buffer_sizes": row["strategy_buffer_sizes"],
            "regret_loss": row["regret_loss"], "strategy_loss": row["strategy_loss"],
            "regret_learning_rate": trainer.regret_optimizers[0].param_groups[0]["lr"],
            "regret_learning_rates": rates_used,
            "regret_fit_metrics": row["regret_fit_metrics"],
            "regret_lr_ema": list(controller.ratio_ema) if controller is not None else None,
            "next_regret_learning_rates": list(controller.learning_rates) if controller is not None else None,
            "strategy_learning_rate": trainer.strategy_optimizers[0].param_groups[0]["lr"],
            "action_sampling": row["action_sampling"],
            "timing": row["timing"],
            "target_noise": noise,
        })
        if trainer.iteration % args.snapshot_every == 0 or trainer.iteration == args.iterations:
            progress["pending"] = True
            checkpoint(trainer, run, progress)
            finish_snapshot(trainer, run, progress, async_o4=args.async_o4)
            progress["pending"] = False
            print(f"[snapshot] {args.arm} iter={trainer.iteration} "+
                  f"train={progress['training_s']/60:.1f}m", flush=True)
        elif trainer.iteration % 50 == 0:
            print(f"[train] {args.arm} iter={trainer.iteration} "+
                  f"train={progress['training_s']/60:.1f}m", flush=True)
    if trainer.iteration % args.snapshot_every or trainer.iteration < args.iterations:
        checkpoint(trainer, run, progress)
    status = "complete" if trainer.iteration >= args.iterations else "paused"
    atomic_json(run / "summary.json", {"status": status,
                "iteration": trainer.iteration,
                "measured_training_min": progress["training_s"] / 60,
                "updated_utc": utc()})
    print(f"[done] {args.arm} {status}", flush=True)


def evaluate(args: argparse.Namespace) -> None:
    run = args.output_root / args.arm
    out = run / f"evaluations_{args.kind}.jsonl"
    evaluator = ROOT / "scripts/evaluate_cfr_plus_18_fit_snapshot.py"
    env = os.environ.copy()
    env.update({"CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    while not (args.output_root / "STOP_EVALUATORS").exists():
        done = {json.loads(line)["snapshot"] for line in out.read_text().splitlines()
                if line.strip()} if out.exists() else set()
        found = False
        filename = "READY.json" if args.kind == "o4" else f"{args.kind.upper()}_READY.json"
        for ready_path in sorted((run / "policy_snapshots").glob(f"*/{filename}")):
            ready = json.loads(ready_path.read_text())
            label = ready["snapshot"]
            if label in done:
                continue
            result = subprocess.run([sys.executable, str(evaluator),
                                     ready["policy_dir"]], cwd=ROOT, env=env,
                                    capture_output=True, text=True, timeout=900)
            if result.returncode:
                print(f"[eval failure] {args.arm} {args.kind} {label}: {result.stderr[-1000:]}", flush=True)
                time.sleep(20)
                continue
            score = json.loads(result.stdout.splitlines()[-1])
            append_jsonl(out, {**score, "arm": args.arm, "policy_kind": args.kind,
                          "snapshot": label, "iteration": ready["iteration"],
                          "measured_training_min": ready["measured_training_min"],
                          "utc": utc()})
            found = True
            print(f"[eval] {args.arm} {args.kind} {label} x={score['exploitability']:.6g}", flush=True)
        if not found:
            time.sleep(10)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("train", "fit-one", "eval"))
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--kind", choices=("o4", "online", "current"))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--iterations", type=int, default=TOTAL_ITERATIONS)
    parser.add_argument("--traversal-batch-size", type=int, default=512)
    parser.add_argument("--snapshot-every", type=int, default=SNAPSHOT_EVERY)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--allow-exact", action="store_true",
                        help="Train the distinct 18e game with Call and Exact terminal actions")
    parser.add_argument("--resume-from", type=Path,
                        help="Fork a completed checkpoint into a new run directory")
    parser.add_argument("--regret-lr", type=float,
                        help="Regret optimizer rate; strategy optimizer is unchanged")
    parser.add_argument("--regret-schedule", choices=("none", "inverse_sqrt", "inverse"),
                        default="none")
    parser.add_argument("--track-regret-fit-metrics", action="store_true")
    parser.add_argument("--regret-controller", action="store_true")
    parser.add_argument("--async-o4", action="store_true",
                        help="Freeze O4 inputs at snapshots and let a separate fitter process them")
    args = parser.parse_args()
    if args.command == "fit-one" and args.input is None:
        parser.error("fit-one requires --input")
    if args.command in ("train", "eval") and (args.output_root is None or args.arm is None):
        parser.error(f"{args.command} requires --output-root and --arm")
    if args.command == "eval" and args.kind is None:
        parser.error("eval requires --kind")
    if args.command == "train" and (args.resume_from is None) != (args.regret_lr is None):
        parser.error("--resume-from and --regret-lr must be supplied together")
    if args.command == "train" and args.resume_from is not None:
        if args.arm not in ("C_plus_lo", "C_plus_hi") or args.regret_lr <= 0:
            parser.error("a continuation needs a C_plus arm and positive regret rate")
    if args.command == "train" and args.arm in ("O_sqrt", "O_inverse", "O_inverse_P"):
        expected_schedule = "inverse_sqrt" if args.arm == "O_sqrt" else "inverse"
        if args.regret_schedule != expected_schedule or args.resume_from is not None:
            parser.error(f"{args.arm} requires --regret-schedule {expected_schedule}")
    if args.command == "train" and (
        (args.arm == ADAPTIVE_ARM) != args.regret_controller
        or (args.regret_controller and (args.regret_schedule != "none" or not args.track_regret_fit_metrics))
    ):
        parser.error(f"{ADAPTIVE_ARM} requires --regret-controller and --track-regret-fit-metrics")
    if args.command == "fit-one":
        fit_one(args.input, int(os.environ.get("RECIPE_FIT_STEPS", "5000")),
                int(os.environ.get("RECIPE_FIT_BATCH", "16384")), 2,
                os.environ.get("RECIPE_DEVICE", "cuda"))
    elif args.command == "train":
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
