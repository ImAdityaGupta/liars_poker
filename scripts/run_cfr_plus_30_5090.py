#!/usr/bin/env python3
"""Single-trajectory 30-claim neural CFR+ run with O4 policy snapshots."""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.core import GameSpec
from scripts.run_cfr_plus_18_neural_o4_cpu import (
    append_jsonl, atomic_json, fit_one, freeze_input, publish_current, publish_online, utc,
)


SPEC = GameSpec(ranks=5, suits=4, hand_size=3,
                claim_kinds=("RankHigh", "Pair", "TwoPair", "Trips", "Quads"),
                suit_symmetry=True)


def settings(args):
    config = {
        "spec": json.loads(SPEC.to_json()), "seed": 17,
        "regret_hidden_sizes": [2048, 2048], "strategy_hidden_sizes": [1024, 1024],
        "regret_train_steps": 24 if not args.smoke else 1,
        "strategy_train_steps": 6 if not args.smoke else 1,
        "regret_batch_size": 4096 if not args.smoke else 32,
        "regret_buffer_capacity": args.regret_buffer_capacity if not args.smoke else 4096,
        "strategy_buffer_capacity": 8_000_000 if not args.smoke else 4096,
        "traversal_batch_size": args.traversal_batch_size,
        "k_start": args.k_start, "k_end": args.k_end,
        "ramp_hours": args.ramp_hours, "snapshot_minutes": args.snapshot_minutes,
        "lr_initial": 1e-3, "lr_floor": args.lr_floor,
        "lr_warmup_iterations": args.lr_warmup_iterations,
        "o4_steps": args.o4_steps, "o4_batch": args.o4_batch,
        "target_mode": "aggregate_then_clip", "accumulation_mode": "cumulative",
        "reach_mode": "none", "call_averaging": False,
    }
    if args.regret_lr_constant is not None:
        config["regret_lr_constant"] = args.regret_lr_constant
    return config


def make_trainer(config):
    trainer = DeepCFRPlusTrainer(
        SPEC, device="cuda", seed=config["seed"],
        regret_hidden_sizes=(2048, 2048), strategy_hidden_sizes=(1024, 1024),
        learning_rate=1e-3, batch_size=1024, regret_batch_size=config["regret_batch_size"],
        regret_train_steps=config["regret_train_steps"],
        strategy_train_steps=config["strategy_train_steps"],
        regret_buffer_capacity=config["regret_buffer_capacity"],
        strategy_buffer_capacity=config["strategy_buffer_capacity"],
        regret_target_mode="aggregate_then_clip", regret_accumulation_mode="cumulative",
        regret_increment_reach_mode="none", regret_positive_weight=0.0,
        strategy_weighting="linear", traversal_backend="gpu_native",
        traversal_batch_size=config["traversal_batch_size"],
        device_replay=True, strategy_replay_device="cpu", fused_optimizer=True,
        strategy_reservoir_sampler=config.get("strategy_reservoir_sampler"),
        validation_fraction=0.0, call_averaging=False,
    )
    for buffer in trainer.regret_buffers:
        buffer.require_no_overwrite = True
    return trainer


def checkpoint(trainer, run, progress):
    final = run / "latest_checkpoint.pt"
    previous = final.stat().st_size if final.exists() else 0
    if shutil.disk_usage(run).free < max(previous, 4 * 1024**3) + 4 * 1024**3:
        raise OSError(f"Insufficient disk space for atomic checkpoint: {run}")
    staged = run / "latest_checkpoint.pt.tmp"
    try:
        state = trainer.checkpoint_dict()
        state["experiment_progress"] = dict(progress)
        torch.save(state, staged)
        os.replace(staged, final)
    finally:
        staged.unlink(missing_ok=True)
    atomic_json(run / "controller_state.json", progress)


def archive_checkpoint(run: Path, label: str, keep_recent: int) -> None:
    archive_dir = run / "checkpoints"
    archive_dir.mkdir(exist_ok=True)
    archive = archive_dir / f"{label}.pt"
    if not archive.exists():
        os.link(run / "latest_checkpoint.pt", archive)
    archives = sorted(
        (path for path in archive_dir.glob("*m.pt") if path.stem[:-1].isdigit()),
        key=lambda path: int(path.stem[:-1]),
    )
    for expired in archives[:-keep_recent]:
        expired.unlink()
    print(f"[checkpoint] {archive}", flush=True)


def root_counts(progress, config):
    fraction = min(1.0, progress["measured_training_s"] / (config["ramp_hours"] * 3600))
    base = config["k_start"] + (config["k_end"] - config["k_start"]) * fraction
    k = max(1, int(round(base / 64)) * 64) if base >= 64 else max(1, int(round(base)))
    if k >= 64:
        return max(64, int(round(0.6 * k / 64)) * 64), max(64, int(round(2.4 * k / 64)) * 64)
    return max(1, int(round(0.6 * k))), max(1, int(round(2.4 * k)))


def finish_snapshot(trainer, run, progress, config, keep_recent, archive_minutes):
    label = progress["pending_snapshot"]
    if label is None:
        return
    directory = run / "snapshots" / label
    directory.mkdir(parents=True, exist_ok=True)
    publish_online(trainer, directory, progress)
    publish_current(trainer, directory, progress)
    ready = directory / "READY.json"
    if not ready.exists():
        final = directory / "FIT_INPUT.pt"
        if not final.exists():
            staged = directory / "FIT_INPUT.pt.tmp"
            freeze_input(trainer, staged, progress)
            os.replace(staged, final)
        fit_one(final, config["o4_steps"], config["o4_batch"], 2, device="cuda")
    progress["pending_snapshot"] = None
    checkpoint(trainer, run, progress)
    if int(label[:-1]) % archive_minutes == 0:
        archive_checkpoint(run, label, keep_recent)
    append_jsonl(run / "snapshots.jsonl", {
        "utc": utc(), "snapshot": label, "iteration": trainer.iteration,
        "measured_training_min": progress["measured_training_s"] / 60,
        "ready": str(ready),
    })


def run(args):
    torch.set_num_threads(2)
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    config = settings(args)
    manifest = run_dir / "manifest.json"
    saved = run_dir / "latest_checkpoint.pt"
    if saved.exists():
        if json.loads(manifest.read_text(encoding="utf-8"))["settings"] != config:
            raise ValueError("Manifest differs from checkpoint; refusing to resume")
        state = torch.load(saved, map_location="cpu", weights_only=False)
        progress = state["experiment_progress"]
        del state
        trainer = DeepCFRPlusTrainer.load_checkpoint(saved, device="cuda")
        if trainer.iteration != progress["iteration"]:
            raise ValueError("Trainer iteration differs from saved progress")
        for buffer in trainer.regret_buffers:
            buffer.require_no_overwrite = True
        print(f"[resume] iter={trainer.iteration} train={progress['measured_training_s']/60:.2f}m", flush=True)
    elif args.fork_from_checkpoint is not None:
        if manifest.exists():
            raise RuntimeError("Manifest exists but checkpoint is missing")
        source = args.fork_from_checkpoint.resolve(strict=True)
        source_run = source.parent.parent if source.parent.name in {"fork_sources", "checkpoints"} else source.parent
        source_settings = json.loads((source_run / "manifest.json").read_text(encoding="utf-8"))["settings"]
        if ({key: value for key, value in source_settings.items() if key != "regret_lr_constant"} !=
                {key: value for key, value in config.items() if key != "regret_lr_constant"}):
            raise ValueError("Fork source settings differ beyond the regret learning rate")
        state = torch.load(source, map_location="cpu", weights_only=False)
        progress = state["experiment_progress"]
        del state
        trainer = DeepCFRPlusTrainer.load_checkpoint(source, device="cuda")
        if trainer.iteration != progress["iteration"] or progress["pending_snapshot"] is not None:
            raise ValueError("Fork source is not a completed snapshot checkpoint")
        for buffer in trainer.regret_buffers:
            buffer.require_no_overwrite = True
        atomic_json(manifest, {
            "settings": config, "created_utc": utc(),
            "fork_source": str(source), "fork_iteration": trainer.iteration,
            "fork_measured_training_min": progress["measured_training_s"] / 60,
        })
        checkpoint(trainer, run_dir, progress)
        archive_checkpoint(run_dir, f"{round(progress['measured_training_s']/60):04d}m",
                           args.keep_recent_checkpoints)
        print(f"[fork] source={source} iter={trainer.iteration} "
              f"train={progress['measured_training_s']/60:.2f}m", flush=True)
    else:
        if manifest.exists():
            raise RuntimeError("Manifest exists but checkpoint is missing")
        trainer = make_trainer(config)
        progress = {"iteration": 0, "measured_training_s": 0.0,
                    "next_snapshot_s": 60 * config["snapshot_minutes"],
                    "pending_snapshot": None, "cumulative_roots": [0, 0]}
        atomic_json(manifest, {"settings": config, "created_utc": utc()})
        checkpoint(trainer, run_dir, progress)
    finish_snapshot(trainer, run_dir, progress, config, args.keep_recent_checkpoints,
                    args.archive_checkpoint_minutes)
    atomic_json(run_dir / "summary.json", {
        "status": "running", **progress, "updated_utc": utc(),
    })

    stop = [False]
    def stop_after_iteration(_signal, _frame):
        stop[0] = True
    signal.signal(signal.SIGINT, stop_after_iteration)
    signal.signal(signal.SIGTERM, stop_after_iteration)
    last_print = time.monotonic()
    while not stop[0] and not (run_dir / "PAUSE").exists():
        if args.max_iterations and trainer.iteration >= args.max_iterations:
            break
        if args.stop_training_minutes and progress["measured_training_s"] >= 60 * args.stop_training_minutes:
            break
        counts = root_counts(progress, config)
        learning_rate = config.get("regret_lr_constant")
        if learning_rate is None:
            learning_rate = max(config["lr_floor"], config["lr_initial"] *
                                min(1.0, config["lr_warmup_iterations"] / (trainer.iteration + 1)))
        trainer.regret_fit_learning_rate = learning_rate
        started = time.perf_counter()
        result = trainer.run_iteration(traversals_per_player=counts)
        elapsed = time.perf_counter() - started
        if not all(math.isfinite(float(value)) for value in result["regret_loss"] + result["strategy_loss"]):
            raise FloatingPointError("Non-finite loss; previous checkpoint remains valid")
        progress["iteration"] = trainer.iteration
        progress["measured_training_s"] += elapsed
        progress["cumulative_roots"] = [a + b for a, b in zip(progress["cumulative_roots"], counts)]
        append_jsonl(run_dir / "training.jsonl", {
            "utc": utc(), "iteration": trainer.iteration,
            "measured_training_min": progress["measured_training_s"] / 60,
            "iteration_s": elapsed, "roots_by_player": counts,
            "cumulative_roots": progress["cumulative_roots"],
            "regret_learning_rate": learning_rate,
            "regret_loss": result["regret_loss"], "strategy_loss": result["strategy_loss"],
            "regret_records": result["new_regret_records"],
            "visited_infosets": result["visited_infosets"],
            "strategy_records": result["new_strategy_records"],
            "strategy_buffer_sizes": result["strategy_buffer_sizes"],
            "timing": result["timing"],
        })
        if time.monotonic() - last_print >= 60:
            print(f"[train] {progress['measured_training_s']/60:.1f}m iter={trainer.iteration} "
                  f"roots={counts} iter_s={elapsed:.2f} rows={result['new_regret_records']}", flush=True)
            last_print = time.monotonic()
        if progress["measured_training_s"] >= progress["next_snapshot_s"]:
            label = f"{round(progress['next_snapshot_s']/60):04d}m"
            progress["next_snapshot_s"] += 60 * config["snapshot_minutes"]
            progress["pending_snapshot"] = label
            checkpoint(trainer, run_dir, progress)
            finish_snapshot(trainer, run_dir, progress, config, args.keep_recent_checkpoints,
                            args.archive_checkpoint_minutes)
            atomic_json(run_dir / "summary.json", {
                "status": "running", **progress, "updated_utc": utc(),
            })
            print(f"[snapshot] {label} iter={trainer.iteration}", flush=True)
    checkpoint(trainer, run_dir, progress)
    atomic_json(run_dir / "summary.json", {
        "status": ("max_iterations" if args.max_iterations and trainer.iteration >= args.max_iterations
                   else "max_training_minutes" if args.stop_training_minutes and
                   progress["measured_training_s"] >= 60 * args.stop_training_minutes
                   else "paused"),
        **progress, "updated_utc": utc(),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--snapshot-minutes", type=float, default=30)
    parser.add_argument("--ramp-hours", type=float, default=24)
    parser.add_argument("--k-start", type=int, default=1024)
    parser.add_argument("--k-end", type=int, default=16384)
    parser.add_argument("--traversal-batch-size", type=int, default=1024)
    parser.add_argument("--regret-buffer-capacity", type=int, default=2_000_000)
    parser.add_argument("--lr-warmup-iterations", type=int, default=1000)
    parser.add_argument("--lr-floor", type=float, default=3e-5)
    parser.add_argument("--regret-lr-constant", type=float)
    parser.add_argument("--fork-from-checkpoint", type=Path)
    parser.add_argument("--keep-recent-checkpoints", type=int, default=24)
    parser.add_argument("--archive-checkpoint-minutes", type=int, default=30)
    parser.add_argument("--stop-training-minutes", type=float, default=0)
    parser.add_argument("--o4-steps", type=int, default=5000)
    parser.add_argument("--o4-batch", type=int, default=16384)
    parser.add_argument("--max-iterations", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if min(args.snapshot_minutes, args.ramp_hours, args.k_start, args.k_end,
           args.traversal_batch_size, args.regret_buffer_capacity,
           args.lr_warmup_iterations, args.lr_floor,
           args.o4_steps, args.o4_batch, args.keep_recent_checkpoints,
           args.archive_checkpoint_minutes) <= 0:
        parser.error("All schedule and fit parameters must be positive")
    if args.regret_lr_constant is not None and args.regret_lr_constant <= 0:
        parser.error("--regret-lr-constant must be positive")
    if args.stop_training_minutes < 0:
        parser.error("--stop-training-minutes cannot be negative")
    run(args)


if __name__ == "__main__":
    main()
