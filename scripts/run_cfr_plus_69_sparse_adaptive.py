#!/usr/bin/env python3
"""Train 69-claim neural CFR+ with sparse own actions and recursive Q."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from liars_poker.algo.action_value_baseline import ActionValueFitter, ActionValueReplay
from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.algo.regret_lr_controller import AdaptiveRegretLRController
from liars_poker.core import GameSpec
from liars_poker.env import rules_for_spec
from scripts.cfr_plus_69_edge_budget import allocated_roots, observe as observe_edges, target_edges
from scripts.run_cfr_plus_18_neural_o4_cpu import (
    append_jsonl, atomic_json, freeze_input, publish_current, publish_online, utc,
)

SPEC = GameSpec(
    ranks=6, suits=4, hand_size=4,
    claim_kinds=("RankHigh", "Pair", "TwoPair", "Trips", "FullHouse", "Quads"),
    suit_symmetry=True,
)


def read_gpu_telemetry():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            check=True, capture_output=True, text=True, timeout=3,
        )
        values = [int(value.strip()) for value in result.stdout.splitlines()[0].split(",")]
        if len(values) != 3:
            return {}
        return {"gpu_utilization_percent": values[0],
                "gpu_memory_used_mib": values[1], "gpu_memory_total_mib": values[2]}
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return {}


def settings(args: argparse.Namespace) -> dict:
    config = {
        "spec": json.loads(SPEC.to_json()), "seed": args.seed,
        "regret_hidden_sizes": [2048, 2048], "strategy_hidden_sizes": [1024, 1024],
        "regret_train_steps": 1 if args.smoke else getattr(args, "regret_train_steps", 24),
        "strategy_train_steps": 1 if args.smoke else getattr(args, "strategy_train_steps", 6),
        "regret_batch_size": 32 if args.smoke else args.regret_batch_size,
        "regret_buffer_capacity": 8192 if args.smoke else 8_000_000,
        "strategy_buffer_capacity": 8192 if args.smoke else 8_000_000,
        "traversal_batch_size": args.traversal_batch_size,
        "k_start": args.k_start, "k_end": args.k_end,
        "ramp_iterations": args.ramp_iterations,
        "snapshot_minutes": args.snapshot_minutes,
        "checkpoint_minutes": args.checkpoint_minutes,
        "q_fit_minutes": args.q_fit_minutes, "q_fit_steps": args.q_fit_steps,
        "o4_steps": args.o4_steps, "o4_batch": args.o4_batch,
        "action_schedule": [4, 2], "action_priority_count": 1,
        "q_hidden_size": 256, "q_record_limit_per_layer": 128,
        "regret_lr_min": 1e-5, "regret_lr_max": 1e-3,
        "regret_target_mode": "aggregate_then_clip",
        "regret_accumulation_mode": "cumulative",
        "regret_reach_mode": "none", "call_averaging": bool(args.call_averaging_opportunities),
    }
    if args.regret_lr_mode == "fixed":
        config["regret_lr_mode"] = "fixed"
        config["regret_fixed_lr"] = args.regret_fixed_lr
    if getattr(args, "regret_record_weighting", "inverse_path") != "inverse_path":
        config["regret_record_weighting"] = args.regret_record_weighting
    if getattr(args, "checkpoint_format", "gzip") == "zstd":
        config["checkpoint_format"] = "zstd"
    if args.snapshot_schedule_minutes:
        config["snapshot_schedule_minutes"] = list(args.snapshot_schedule_minutes)
    if getattr(args, "action_schedule", None):
        config["action_schedule"] = list(args.action_schedule)
    if getattr(args, "suffix_repeats", 1) != 1:
        config["suffix_repeats"] = args.suffix_repeats
    if args.call_averaging_opportunities:
        config["call_averaging_opportunities"] = args.call_averaging_opportunities
        config["call_averaging_row_cap"] = args.call_averaging_row_cap
        config["call_averaging_cache_size"] = args.call_averaging_cache_size
    if getattr(args, "action_fraction", None) is not None:
        config["action_schedule"] = None
        config["action_fraction"] = args.action_fraction
        config["action_min_claims"] = args.action_min_claims
    if getattr(args, "edge_target", 0):
        config.update(edge_target=args.edge_target, edge_max_k=args.edge_max_k,
                      edge_record_fraction=args.edge_record_fraction,
                      edge_run_minutes=args.edge_run_minutes)
        if args.smoke:
            config["regret_buffer_capacity"] = 1_000_000
    if args.q_fit_iterations is not None or config.get("edge_target"):
        config["q_fit_iterations"] = (args.q_fit_iterations if args.q_fit_iterations is not None
                                      else default_q_fit_iterations(config["edge_target"]))
    if getattr(args, "snapshot_iterations", 0):
        config.update(snapshot_iterations=args.snapshot_iterations,
                      compressed_checkpoint=args.compressed_checkpoint,
                      edge_total_roots=True, edge_control_interval=5)
    if getattr(args, "first_snapshot_iteration", 0):
        config["first_snapshot_iteration"] = args.first_snapshot_iteration
    if getattr(args, "q_priority_count", 0):
        config["q_priority_count"] = args.q_priority_count
    return config


def make_trainer(config: dict) -> DeepCFRPlusTrainer:
    trainer = DeepCFRPlusTrainer(
        SPEC, device="cuda", seed=config["seed"],
        regret_hidden_sizes=(2048, 2048), strategy_hidden_sizes=(1024, 1024),
        learning_rate=1e-3, batch_size=1024,
        regret_batch_size=config["regret_batch_size"],
        regret_train_steps=config["regret_train_steps"],
        strategy_train_steps=config["strategy_train_steps"],
        regret_buffer_capacity=config["regret_buffer_capacity"],
        strategy_buffer_capacity=config["strategy_buffer_capacity"],
        regret_target_mode="aggregate_then_clip",
        regret_record_weighting=config.get("regret_record_weighting", "inverse_path"),
        regret_accumulation_mode="cumulative",
        regret_increment_reach_mode="none", regret_positive_weight=0.0,
        strategy_weighting="linear", traversal_backend="gpu_native",
        traversal_batch_size=config["traversal_batch_size"],
        traverser_action_full_first=True,
        traverser_action_sample_schedule=tuple(config["action_schedule"]) if config["action_schedule"] else None,
        traverser_suffix_repeats=config.get("suffix_repeats", 1),
        traverser_action_sample_fraction=config.get("action_fraction"),
        traverser_action_min_sample_count=config.get("action_min_claims", 1),
        traverser_action_priority_count=1, traverser_action_sample_mode="random",
        opponent_action_value_baseline=True,
        device_replay=True, strategy_replay_device="cpu", fused_optimizer=True,
        strategy_reservoir_sampler="skip_ahead",
        validation_fraction=0.0, call_averaging=config["call_averaging"],
        call_averaging_opportunities=config.get("call_averaging_opportunities"),
        call_averaging_row_cap=config.get("call_averaging_row_cap", 65_536),
        call_averaging_cache_size=config.get("call_averaging_cache_size", 0),
        track_regret_fit_metrics=True,
    )
    for buffer in trainer.regret_buffers:
        buffer.require_no_overwrite = True
    trainer.action_value_record_limit_per_layer = config["q_record_limit_per_layer"]
    return trainer


def install_q(trainer: DeepCFRPlusTrainer, fitter: ActionValueFitter, run: Path) -> None:
    path = run / "action_value_model.pt"
    staged = run / "action_value_model.pt.tmp"
    fitter.save_inference(staged)
    os.replace(staged, path)
    mode = "learned" if fitter.ready else "none"
    model_path = str(path) if fitter.ready else None
    if (trainer.traverser_action_baseline != mode
            or trainer.action_value_model_path != model_path):
        trainer.traverser_action_baseline = mode
        trainer.action_value_model_path = model_path
        trainer._gpu_traverser = None
    elif fitter.ready and trainer._gpu_traverser is not None:
        trainer._gpu_traverser.action_value_model.load_state_dict(fitter.model.state_dict())


def save_checkpoint(trainer: DeepCFRPlusTrainer, run: Path, progress: dict,
                    replay: ActionValueReplay, fitter: ActionValueFitter,
                    controller: AdaptiveRegretLRController) -> None:
    manifest = json.loads((run / "manifest.json").read_text()) if (run / "manifest.json").exists() else {}
    manifest_settings = manifest.get("settings", {})
    checkpoint_name = ("latest_checkpoint.pt.zst" if manifest_settings.get("checkpoint_format") == "zstd"
                       else "latest_checkpoint.pt.gz" if manifest_settings.get("compressed_checkpoint")
                       else "latest_checkpoint.pt")
    final = run / checkpoint_name
    previous = final.stat().st_size if final.exists() else 0
    reserve = (4 if final.suffix == ".zst" and os.environ.get("CFR69_FORK_TMPDIR")
               else 8 if final.suffix in {".gz", ".zst"} else 4)
    if shutil.disk_usage(run).free < max(previous, 4 * 1024**3) + reserve * 1024**3:
        raise OSError(f"Insufficient disk space for atomic checkpoint: {run}")
    staged = final.with_name(final.name + ".tmp")
    try:
        progress["checkpoint_id"] = uuid.uuid4().hex
        state = trainer.checkpoint_dict()
        state["experiment_progress"] = dict(progress)
        state["action_value_replay"] = replay.state_dict()
        state["action_value_fitter"] = fitter.state_dict()
        state["regret_lr_controller"] = controller.state_dict()
        if final.suffix == ".gz":
            with gzip.open(staged, "wb", compresslevel=1) as output:
                torch.save(state, output)
        elif final.suffix == ".zst":
            compressor = subprocess.Popen(
                ["zstd", "-q", "-3", "-T4", "-f", "-o", str(staged)],
                stdin=subprocess.PIPE,
            )
            try:
                torch.save(state, compressor.stdin)
                compressor.stdin.close()
                if compressor.wait() != 0:
                    raise RuntimeError("zstd checkpoint compression failed")
            except BaseException:
                if not compressor.stdin.closed:
                    compressor.stdin.close()
                if compressor.poll() is None:
                    compressor.kill()
                compressor.wait()
                raise
        else:
            torch.save(state, staged)
        os.replace(staged, final)
    finally:
        staged.unlink(missing_ok=True)
    atomic_json(run / "controller_state.json", progress)


def reconciled_progress(checkpoint_progress: dict, sidecar: dict) -> dict:
    identifier = checkpoint_progress.get("checkpoint_id")
    if (identifier and sidecar.get("checkpoint_id") == identifier
            and sidecar.get("iteration") == checkpoint_progress.get("iteration")):
        return dict(sidecar)
    return dict(checkpoint_progress)


def save_progress_if_checkpoint_current(trainer, run, progress, last_saved_iteration, config):
    if (config.get("snapshot_iterations") and progress.get("checkpoint_id")
            and last_saved_iteration == trainer.iteration):
        atomic_json(run / "controller_state.json", progress)
        return True
    return False


def root_counts(iteration: int, config: dict, progress: dict) -> tuple[int, int]:
    if config.get("edge_target"):
        return allocated_roots(config, progress)
    fraction = min(1.0, iteration / config["ramp_iterations"])
    base = config["k_start"] + (config["k_end"] - config["k_start"]) * fraction
    if base < 64:
        nominal = max(1, round(base))
        desired = (max(1, round(0.6 * nominal)), max(1, round(2.4 * nominal)))
    else:
        nominal = round(base / 64) * 64
        desired = (max(64, round(0.6 * nominal / 64) * 64),
                   max(64, round(2.4 * nominal / 64) * 64))
    rates = progress["regret_records_per_root"]
    capacity = config["regret_buffer_capacity"]
    return tuple(
        min(count, max(64, math.floor((0.8 * capacity / rate) / 64) * 64)) if rate > 0 else count
        for count, rate in zip(desired, rates)
    )


def save_snapshot(trainer: DeepCFRPlusTrainer, run: Path, progress: dict, config: dict) -> None:
    label = progress["pending_snapshot"]
    if label is None:
        return
    snapshot_start = time.perf_counter()
    snapshot = run / "snapshots" / label
    snapshot.mkdir(parents=True, exist_ok=True)
    ready = snapshot / "READY.json"
    prior_metadata = next(
        (path for path in (ready, snapshot / "ONLINE_READY.json", snapshot / "CURRENT_READY.json")
         if path.exists()),
        None,
    )
    if prior_metadata is not None:
        existing = json.loads(prior_metadata.read_text(encoding="utf-8"))
        if existing["iteration"] != trainer.iteration:
            orphan = run / "orphaned_snapshots" / f"{label}_iter{existing['iteration']}"
            orphan.parent.mkdir(exist_ok=True)
            if orphan.exists():
                raise RuntimeError(f"Cannot preserve prior snapshot: {orphan}")
            os.replace(snapshot, orphan)
            snapshot.mkdir()
    if not config.get("snapshot_iterations"):
        if config.get("edge_target"):
            with torch.random.fork_rng(devices=[trainer.device.index or 0]):
                publish_online(trainer, snapshot, progress)
                publish_current(trainer, snapshot, progress)
        else:
            publish_online(trainer, snapshot, progress)
            publish_current(trainer, snapshot, progress)
    ready = snapshot / "READY.json"
    if not ready.exists():
        fit_input = snapshot / "FIT_INPUT.pt"
        if not fit_input.exists():
            staged = snapshot / "FIT_INPUT.pt.tmp"
            freeze_input(trainer, staged, progress)
            os.replace(staged, fit_input)
        command = [sys.executable, "-u", "-c",
                   "import sys; from pathlib import Path; "
                   "from scripts.run_cfr_plus_18_neural_o4_cpu import fit_one; "
                   "fit_one(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), 2, device='cuda')",
                   str(fit_input), str(config["o4_steps"]), str(config["o4_batch"])]
        if trainer.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        subprocess.run(command, cwd=ROOT, check=True)
    metadata = json.loads(ready.read_text(encoding="utf-8"))
    metadata["cumulative_sampled_claim_edges"] = progress["cumulative_sampled_claim_edges"]
    atomic_json(ready, metadata)
    progress["pending_snapshot"] = None
    snapshot_s = time.perf_counter() - snapshot_start
    progress["o4_wall_s"] = progress.get("o4_wall_s", 0.0) + snapshot_s
    append_jsonl(run / "snapshots.jsonl", {
        "utc": utc(), "snapshot": label, "iteration": trainer.iteration,
        "measured_training_min": progress["measured_training_s"] / 60,
        "fork_training_min": (progress["measured_training_s"]
                              - progress.get("fork_start_training_s", 0.0)) / 60,
        "snapshot_s": snapshot_s,
        "ready": str(ready),
    })


def save_current_observer(trainer: DeepCFRPlusTrainer, run: Path, progress: dict) -> None:
    settings_path = run / "current_policy_observer.json"
    if not settings_path.exists():
        return
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    start_iteration = int(settings["start_iteration"])
    cadence = int(settings["cadence_iterations"])
    if cadence <= 0:
        raise ValueError("Current-policy observer cadence must be positive")
    if trainer.iteration < start_iteration or (trainer.iteration - start_iteration) % cadence:
        return
    directory = run / "current_policy_observer" / f"{trainer.iteration:08d}i"
    devices = [trainer.device.index or 0] if trainer.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        publish_current(trainer, directory, progress)
    metadata = json.loads((directory / "CURRENT_READY.json").read_text(encoding="utf-8"))
    metadata["cumulative_sampled_claim_edges"] = progress["cumulative_sampled_claim_edges"]
    atomic_json(directory / "CURRENT_READY.json", metadata)


def prepare_fork(source: Path, run: Path, config: dict) -> None:
    source_config = json.loads((source / "manifest.json").read_text(encoding="utf-8"))["settings"]
    source_checkpoint = source / ("latest_checkpoint.pt.zst" if source_config.get("checkpoint_format") == "zstd"
                                  else "latest_checkpoint.pt.gz" if source_config.get("compressed_checkpoint")
                                  else "latest_checkpoint.pt")
    if not source_checkpoint.is_file():
        raise FileNotFoundError(source_checkpoint)
    if (run / "manifest.json").exists() or any(run.glob("latest_checkpoint.pt*")):
        raise RuntimeError(f"Fork destination already exists: {run}")
    differing = {
        name for name in set(source_config) | set(config)
        if source_config.get(name) != config.get(name)
    }
    allowed = {"regret_lr_mode", "regret_fixed_lr", "snapshot_schedule_minutes",
               "regret_train_steps", "regret_batch_size", "strategy_train_steps", "edge_target",
               "q_fit_iterations", "snapshot_iterations", "first_snapshot_iteration",
               "action_schedule", "suffix_repeats", "call_averaging",
               "call_averaging_opportunities", "call_averaging_row_cap",
               "call_averaging_cache_size"}
    if differing - allowed:
        raise ValueError(f"Fork changes incompatible settings: {sorted(differing)}")
    fork_tmpdir = Path(os.environ.get("CFR69_FORK_TMPDIR", run))
    restored = fork_tmpdir / f"{run.name}_fork_source_checkpoint.pt"
    try:
        if source_checkpoint.suffix == ".zst":
            subprocess.run(["zstd", "-q", "-d", "-f", str(source_checkpoint), "-o", str(restored)], check=True)
        elif source_checkpoint.suffix == ".gz":
            with gzip.open(source_checkpoint, "rb") as compressed, restored.open("wb") as output:
                shutil.copyfileobj(compressed, output)
        state = torch.load(restored if source_checkpoint.suffix in (".zst", ".gz") else source_checkpoint,
                           map_location="cpu", weights_only=False)
    finally:
        restored.unlink(missing_ok=True)
    sidecar_path = source / "controller_state.json"
    sidecar = json.loads(sidecar_path.read_text()) if sidecar_path.exists() else {}
    progress = reconciled_progress(state["experiment_progress"], sidecar)
    if progress.get("pending_snapshot") is not None:
        raise ValueError("Complete the source snapshot before forking")
    progress["fork_start_training_s"] = progress["measured_training_s"]
    progress["fork_start_iteration"] = progress["iteration"]
    progress["fork_start_sampled_claim_edges"] = progress.get("cumulative_sampled_claim_edges", 0)
    progress["fork_start_roots"] = list(progress["cumulative_roots"])
    progress["snapshot_index"] = 0
    schedule = config.get("snapshot_schedule_minutes", [])
    first_minutes = schedule[0] if schedule else config["snapshot_minutes"]
    progress["next_snapshot_s"] = progress["measured_training_s"] + 60 * first_minutes
    progress["next_checkpoint_s"] = progress["measured_training_s"] + 60 * config["checkpoint_minutes"]
    progress["next_q_fit_iteration"] = next_q_fit_iteration(progress["iteration"], config["q_fit_iterations"])
    if source_config.get("edge_target") != config.get("edge_target"):
        edge_controller = progress["edge_controller"]
        ratio = config["edge_target"] / source_config["edge_target"]
        edge_controller["nominal_k"] = min(config["edge_max_k"],
                                           max(5, round(edge_controller["nominal_k"] * ratio / 5) * 5))
        edge_controller["target_edges"] = config["edge_target"]
        edge_controller["block_edges"] = 0
        edge_controller["block_iterations"] = 0
    if source_config.get("action_schedule") != config.get("action_schedule"):
        state["config"]["traverser_action_sample_schedule"] = tuple(config["action_schedule"])
        progress.pop("traversal_batch_controller", None)
        progress["edge_controller"]["block_edges"] = 0
        progress["edge_controller"]["block_iterations"] = 0
    if source_config.get("suffix_repeats", 1) != config.get("suffix_repeats", 1):
        state["config"]["traverser_suffix_repeats"] = config["suffix_repeats"]
        progress.pop("traversal_batch_controller", None)
        edge_controller = progress["edge_controller"]
        edge_controller["nominal_k"] = max(5, round(edge_controller["nominal_k"] / 4 / 5) * 5)
        edge_controller["block_edges"] = 0
        edge_controller["block_iterations"] = 0
    if source_config.get("call_averaging") != config.get("call_averaging"):
        state["config"]["call_averaging"] = config["call_averaging"]
        state["config"]["call_averaging_opportunities"] = config.get("call_averaging_opportunities")
        state["config"]["call_averaging_row_cap"] = config.get("call_averaging_row_cap", 65_536)
        state["config"]["call_averaging_cache_size"] = config.get("call_averaging_cache_size", 0)
        progress.pop("traversal_batch_controller", None)
    state["config"]["regret_train_steps"] = config["regret_train_steps"]
    state["config"]["regret_batch_size"] = config["regret_batch_size"]
    state["config"]["strategy_train_steps"] = config["strategy_train_steps"]
    state["experiment_progress"] = progress
    final = run / ("latest_checkpoint.pt.zst" if config.get("checkpoint_format") == "zstd"
                   else "latest_checkpoint.pt.gz" if config.get("compressed_checkpoint")
                   else "latest_checkpoint.pt")
    staged = final.with_name(final.name + ".tmp")
    try:
        if final.suffix == ".zst":
            compressor = subprocess.Popen(["zstd", "-q", "-3", "-T4", "-f", "-o", str(staged)],
                                          stdin=subprocess.PIPE)
            try:
                torch.save(state, compressor.stdin)
                compressor.stdin.close()
                if compressor.wait() != 0:
                    raise RuntimeError("zstd fork checkpoint compression failed")
            except BaseException:
                if not compressor.stdin.closed:
                    compressor.stdin.close()
                if compressor.poll() is None:
                    compressor.kill()
                compressor.wait()
                raise
        elif final.suffix == ".gz":
            with gzip.open(staged, "wb", compresslevel=1) as output:
                torch.save(state, output)
        else:
            torch.save(state, staged)
        os.replace(staged, final)
        atomic_json(run / "manifest.json", {
            "settings": config, "created_utc": utc(), "forked_from": str(source.resolve()),
            "fork_iteration": progress["iteration"],
        })
    finally:
        staged.unlink(missing_ok=True)


def configure_snapshot_cadence(progress: dict, minutes: float) -> None:
    if minutes <= 0 or not math.isfinite(minutes):
        raise ValueError("Snapshot cadence must be finite and positive")
    origin = progress.get("fork_start_training_s", 0.0)
    interval = 60 * minutes
    next_index = math.floor((progress["measured_training_s"] - origin) / interval) + 1
    progress["snapshot_cadence_minutes"] = minutes
    progress["next_snapshot_s"] = origin + next_index * interval


def default_q_fit_iterations(edge_target: int) -> int:
    if edge_target <= 0:
        raise ValueError("Intended edge target must be positive")
    return max(1, round(100_000_000 / edge_target))


def next_q_fit_iteration(iteration: int, cadence: int) -> int:
    if cadence <= 0:
        raise ValueError("Q fitting iteration cadence must be positive")
    return (iteration // cadence + 1) * cadence


def reconcile_q_fit_schedule(progress: dict, previous_settings: dict, config: dict) -> None:
    cadence = config.get("q_fit_iterations")
    if cadence and (previous_settings.get("q_fit_iterations") != cadence
                    or progress.get("next_q_fit_iteration") is None):
        progress["next_q_fit_iteration"] = next_q_fit_iteration(progress["iteration"], cadence)


def q_fit_due(progress: dict, config: dict) -> bool:
    if config.get("q_fit_iterations"):
        return progress["iteration"] >= progress["next_q_fit_iteration"]
    return progress["measured_training_s"] >= progress["next_q_fit_s"]


def schedule_snapshot(progress: dict, config: dict) -> str:
    cadence = progress.get("snapshot_cadence_minutes")
    if cadence is not None:
        label_minutes = (progress["next_snapshot_s"]
                         - progress.get("fork_start_training_s", 0.0)) / 60
        progress["next_snapshot_s"] += 60 * cadence
        return f"{round(label_minutes):04d}m"
    schedule = config.get("snapshot_schedule_minutes", [])
    snapshot_index = progress.get("snapshot_index", 0)
    label_minutes = (schedule[snapshot_index] if snapshot_index < len(schedule)
                     else (progress["next_snapshot_s"]
                           - progress.get("fork_start_training_s", 0.0)) / 60)
    progress["snapshot_index"] = snapshot_index + 1
    if progress["snapshot_index"] < len(schedule):
        next_minutes = schedule[progress["snapshot_index"]]
        progress["next_snapshot_s"] = (
            progress.get("fork_start_training_s", 0.0) + 60 * next_minutes
        )
    else:
        progress["next_snapshot_s"] += 60 * config["snapshot_minutes"]
    return f"{round(label_minutes):04d}m"


def load_run(run: Path, config: dict):
    saved = run / "latest_checkpoint.pt"
    restored = saved
    gzip_checkpoint = run / "latest_checkpoint.pt.gz"
    zstd_checkpoint = run / "latest_checkpoint.pt.zst"
    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else None
    if manifest is not None and manifest["settings"] != config:
        old_settings = manifest["settings"]
        differences = {key for key in old_settings.keys() | config.keys()
                       if old_settings.get(key) != config.get(key)}
        unsupported = differences - {"checkpoint_format", "snapshot_iterations", "q_fit_iterations"}
        checkpoint_format_changed_unsafely = (
            "checkpoint_format" in differences
            and (old_settings.get("checkpoint_format") is not None
                 or config.get("checkpoint_format") != "zstd")
        )
        if unsupported or checkpoint_format_changed_unsafely:
            raise ValueError("Manifest differs from checkpoint; refusing to resume")
    if config.get("compressed_checkpoint"):
        compressed = (zstd_checkpoint if config.get("checkpoint_format") == "zstd" and zstd_checkpoint.exists()
                      else gzip_checkpoint)
        if compressed.exists():
            scratch = Path(os.environ.get("CFR69_FORK_TMPDIR", run))
            if shutil.disk_usage(scratch).free < 12 * 1024**3:
                raise OSError("Need 12 GiB free to restore the lossless checkpoint")
            staged = scratch / f"{run.name}_latest_checkpoint.pt.restore"
            try:
                if compressed.suffix == ".zst":
                    subprocess.run(["zstd", "-q", "-d", "-f", str(compressed), "-o", str(staged)], check=True)
                else:
                    with gzip.open(compressed, "rb") as source, staged.open("wb") as output:
                        shutil.copyfileobj(source, output)
                if scratch == run:
                    os.replace(staged, saved)
                else:
                    restored = staged
            finally:
                if scratch == run:
                    staged.unlink(missing_ok=True)
    claim_count = len(rules_for_spec(SPEC).claims)
    input_dim = 2 * SPEC.ranks + claim_count
    if restored.exists():
        state = torch.load(restored, map_location="cpu", weights_only=False)
        restored_rng = (state["torch_random_state"], state["torch_cuda_random_state"]) if config.get("edge_target") else None
        sidecar_path = run / "controller_state.json"
        sidecar = json.loads(sidecar_path.read_text()) if sidecar_path.exists() else {}
        progress = reconciled_progress(state["experiment_progress"], sidecar)
        reconcile_q_fit_schedule(progress, manifest["settings"], config)
        trainer = DeepCFRPlusTrainer.load_checkpoint(restored, device="cuda")
        if (trainer.regret_train_steps != config["regret_train_steps"]
                or trainer.strategy_train_steps != config["strategy_train_steps"]):
            raise ValueError("Checkpoint fitting steps do not match the fork recipe")
        replay = ActionValueReplay.from_state_dict(state["action_value_replay"])
        fitter = ActionValueFitter(input_dim, claim_count + 1, hidden_size=256)
        fitter.load_state_dict(state["action_value_fitter"])
        controller = AdaptiveRegretLRController.from_state_dict(state["regret_lr_controller"])
        if trainer.iteration != progress["iteration"]:
            raise ValueError("Trainer iteration differs from checkpoint progress")
        del state
        if config.get("compressed_checkpoint"):
            restored.unlink()
        if manifest["settings"] != config:
            manifest["settings"] = config
            manifest["settings_updated_utc"] = utc()
            atomic_json(manifest_path, manifest)
        print(f"[resume] iter={trainer.iteration} train={progress['measured_training_s']/60:.2f}m", flush=True)
    else:
        restored_rng = None
        if (run / "manifest.json").exists():
            raise RuntimeError("Manifest exists but checkpoint is missing")
        trainer = make_trainer(config)
        replay = ActionValueReplay(input_dim)
        fitter = ActionValueFitter(input_dim, claim_count + 1, hidden_size=256)
        controller = AdaptiveRegretLRController()
        progress = {
            "iteration": 0, "measured_training_s": 0.0,
            "next_snapshot_s": 60 * config["snapshot_minutes"],
            "next_checkpoint_s": 60 * config["checkpoint_minutes"],
            "next_q_fit_s": min(30.0, 60 * config["q_fit_minutes"]),
            "next_q_fit_iteration": (config["q_fit_iterations"]
                                     if config.get("q_fit_iterations") else None),
            "pending_snapshot": None, "cumulative_roots": [0, 0],
            "cumulative_sampled_claim_edges": 0,
            "cumulative_full_claim_edges": 0,
            "o4_wall_s": 0.0,
            "regret_records_per_root": [0.0, 0.0],
        }
        atomic_json(run / "manifest.json", {"settings": config, "created_utc": utc()})
        save_checkpoint(trainer, run, progress, replay, fitter, controller)
    for buffer in trainer.regret_buffers:
        buffer.require_no_overwrite = True
    trainer.action_value_record_limit_per_layer = config["q_record_limit_per_layer"]
    install_q(trainer, fitter, run)
    if restored_rng is not None:
        torch.set_rng_state(restored_rng[0])
        if restored_rng[1] is not None:
            torch.cuda.set_rng_state_all(restored_rng[1])
    return trainer, progress, replay, fitter, controller


def run(args: argparse.Namespace) -> None:
    torch.set_num_threads(2)
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    config = settings(args)
    if args.fork_from is not None and not (run_dir / "manifest.json").exists():
        prepare_fork(args.fork_from.resolve(), run_dir, config)
    trainer, progress, replay, fitter, controller = load_run(run_dir, config)
    trainer.traverser_action_q_priority_count = config.get("q_priority_count", 0)
    if args.inference_amp_dtype is not None:
        trainer.inference_amp_dtype = args.inference_amp_dtype
    if args.inference_amp_dtype is not None or args.matmul_precision != "highest":
        append_jsonl(run_dir / "events.jsonl", {
            "utc": utc(), "event": "runtime_precision", "iteration": trainer.iteration,
            "inference_amp_dtype": trainer.inference_amp_dtype,
            "matmul_precision": torch.get_float32_matmul_precision(),
        })
    if config.get("snapshot_iterations"):
        trainer.action_value_record_reference_batch = config["traversal_batch_size"]
        if progress.get("q_record_reference_batch") != trainer.action_value_record_reference_batch:
            append_jsonl(run_dir / "events.jsonl", {
                "event": "q_record_reference_batch", "utc": utc(), "iteration": trainer.iteration,
                "reference_batch": trainer.action_value_record_reference_batch,
            })
        progress["q_record_reference_batch"] = trainer.action_value_record_reference_batch
    last_saved_iteration = None
    if args.traversal_batch_override is not None and trainer.traversal_batch_size != args.traversal_batch_override:
        previous_batch = trainer.traversal_batch_size
        trainer.traversal_batch_size = args.traversal_batch_override
        trainer._gpu_traverser = None
        append_jsonl(run_dir / "events.jsonl", {
            "event": "traversal_batch_override", "utc": utc(), "iteration": trainer.iteration,
            "previous_batch": previous_batch, "batch": trainer.traversal_batch_size,
        })
    if args.q_record_limit_override is not None:
        trainer.action_value_record_limit_per_layer = args.q_record_limit_override
        append_jsonl(run_dir / "events.jsonl", {
            "event": "q_record_limit_override", "utc": utc(), "iteration": trainer.iteration,
            "limit": args.q_record_limit_override,
        })
    progress["traversal_batch_size"] = trainer.traversal_batch_size
    progress["q_record_limit_per_layer"] = trainer.action_value_record_limit_per_layer
    batch_controller = None
    if args.adaptive_traversal_batch:
        from liars_poker.algo.traversal_batch_controller import TraversalBatchController
        state = progress.get("traversal_batch_controller")
        batch_controller = (TraversalBatchController.from_state_dict(state) if state else
                            TraversalBatchController((trainer.traversal_batch_size,) * 2,
                                torch.cuda.get_device_properties(trainer.device).total_memory))
        recovery_path = run_dir / "batch_recovery.json"
        if recovery_path.exists():
            recovery = json.loads(recovery_path.read_text())
            batch_controller.set_ceilings(recovery["ceilings"])
        if state is not None and min(batch_controller.batches) == 1:
            previous_batches = list(batch_controller.batches)
            batch_controller.raise_minimum(min(32, args.traversal_batch_override or trainer.traversal_batch_size))
            if batch_controller.batches != previous_batches:
                append_jsonl(run_dir / "events.jsonl", {
                    "utc": utc(), "event": "traversal_batch_minimum_raised",
                    "iteration": trainer.iteration, "previous_batches": previous_batches,
                    "batches": list(batch_controller.batches),
                })
        progress["traversal_batch_controller"] = batch_controller.state_dict()
    save_snapshot(trainer, run_dir, progress, config)
    save_current_observer(trainer, run_dir, progress)
    if args.snapshot_cadence_minutes is not None:
        configure_snapshot_cadence(progress, args.snapshot_cadence_minutes)
        append_jsonl(run_dir / "events.jsonl", {
            "utc": utc(), "event": "snapshot_cadence_changed",
            "iteration": trainer.iteration,
            "snapshot_cadence_minutes": args.snapshot_cadence_minutes,
            "next_snapshot_s": progress["next_snapshot_s"],
        })
    atomic_json(run_dir / "summary.json", {"status": "running", **progress, "updated_utc": utc()})
    stopped = [False]

    def request_stop(_signal, _frame):
        stopped[0] = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    while not stopped[0] and not (run_dir / "PAUSE").exists():
        if args.max_iterations and trainer.iteration >= args.max_iterations:
            break
        if args.stop_training_minutes and progress["measured_training_s"] >= 60 * args.stop_training_minutes:
            break
        counts = root_counts(trainer.iteration, config, progress)
        if config.get("edge_target"):
            target = target_edges(config, run_dir.parent / "edge_target.json")
            previous_target = progress["edge_controller"].get("target_edges", config["edge_target"])
            if target != previous_target:
                append_jsonl(run_dir / "events.jsonl", {
                    "utc": utc(), "event": "edge_target_changed", "iteration": trainer.iteration,
                    "measured_training_s": progress["measured_training_s"],
                    "old_target": previous_target, "new_target": target,
                })
            progress["edge_controller"]["target_edges"] = target
        trainer.regret_fit_learning_rate = None
        learning_rates = (
            [config["regret_fixed_lr"]] * 2
            if config.get("regret_lr_mode") == "fixed" else controller.learning_rates
        )
        for optimizer, rate in zip(trainer.regret_optimizers, learning_rates):
            for group in optimizer.param_groups:
                group["lr"] = rate
        rates_used = list(learning_rates)
        trainer._action_value_records = []
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        if config.get("edge_target") and trainer._gpu_traverser is None:
            from liars_poker.algo.neural_cfr_plus_gpu import GPUDeepCFRPlusTraverser
            with torch.random.fork_rng(devices=[trainer.device.index or 0]):
                trainer._gpu_traverser = GPUDeepCFRPlusTraverser(trainer)
        effective_batches = batch_controller.effective_batches(counts) if batch_controller else None
        result = trainer.run_iteration(
            traversals_per_player=counts,
            traversal_batch_sizes=effective_batches,
            q_record_baseline=(progress["q_record_limit_per_layer"],
                               trainer.traversal_batch_size) if batch_controller else None,
        )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if not all(math.isfinite(float(value)) for value in result["regret_loss"] + result["strategy_loss"]):
            raise FloatingPointError("Non-finite loss; previous checkpoint remains valid")
        if config.get("regret_lr_mode") != "fixed":
            controller.observe(result["regret_fit_metrics"])
        replay.add(trainer._action_value_records, validation=trainer.iteration % 10 == 0)
        trainer._action_value_records = None
        batch_events = []
        if batch_controller is not None:
            batch_events = batch_controller.observe(
                counts, result["traversal_batch_metrics"], result["traversal_s_by_player"],
                result["sampled_claim_edges_by_player"],
            )
            progress["traversal_batch_controller"] = batch_controller.state_dict()
            for event in batch_events:
                append_jsonl(run_dir / "events.jsonl", {
                    "event": "traversal_batch_controller", "utc": utc(),
                    "iteration": trainer.iteration, **event,
                })
        progress["iteration"] = trainer.iteration
        progress["measured_training_s"] += elapsed
        progress["cumulative_roots"] = [a + b for a, b in zip(progress["cumulative_roots"], counts)]
        progress["cumulative_sampled_claim_edges"] = (
            progress.get("cumulative_sampled_claim_edges", 0)
            + result["action_sampling"]["sampled_claim_edges"]
        )
        progress["cumulative_full_claim_edges"] = (
            progress.get("cumulative_full_claim_edges", 0)
            + result["action_sampling"]["full_claim_edges"]
        )
        progress["regret_records_per_root"] = [
            max(float(previous) * 0.8, float(records) / roots)
            for previous, records, roots in zip(
                progress["regret_records_per_root"], result["new_regret_records"], counts
            )
        ]
        if config.get("edge_target"):
            observe_edges(config, progress, result["action_sampling"]["sampled_claim_edges"], target)
        gpu_metrics = read_gpu_telemetry() if trainer.iteration % 5 == 0 else {}
        append_jsonl(run_dir / "training.jsonl", {
            "utc": utc(), "iteration": trainer.iteration,
            "measured_training_min": progress["measured_training_s"] / 60,
            "fork_training_min": (progress["measured_training_s"]
                                  - progress.get("fork_start_training_s", 0.0)) / 60,
            "iteration_s": elapsed, "roots_by_player": counts,
            "traversal_batch_size": trainer.traversal_batch_size,
            "traversal_batches_by_player": (list(effective_batches) if effective_batches else None),
            "desired_traversal_batches_by_player": (list(batch_controller.batches) if batch_controller else None),
            **gpu_metrics,
            "traversal_batch_metrics": result["traversal_batch_metrics"],
            "traversal_batch_events": batch_events,
            "q_record_reference_batch": progress.get("q_record_reference_batch"),
            "q_record_limit_per_layer": trainer.action_value_record_limit_per_layer,
            "cumulative_roots": progress["cumulative_roots"],
            "cumulative_sampled_claim_edges": progress["cumulative_sampled_claim_edges"],
            "cumulative_full_claim_edges": progress["cumulative_full_claim_edges"],
            "regret_learning_rates": rates_used,
            "edge_controller": progress.get("edge_controller"),
            "sampled_claim_edges_by_player": result.get("sampled_claim_edges_by_player"),
            "regret_fit_metrics": result["regret_fit_metrics"],
            "regret_loss": result["regret_loss"], "strategy_loss": result["strategy_loss"],
            "regret_records": result["new_regret_records"],
            "regret_buffer_sizes": result["regret_buffer_sizes"],
            "strategy_records": result["new_strategy_records"],
            "strategy_buffer_sizes": result["strategy_buffer_sizes"],
            "action_sampling": result["action_sampling"], "timing": result["timing"],
            "gpu_peak_allocated_gib": max(
                [torch.cuda.max_memory_allocated()] +
                [sample["peak_bytes"] for player in result["traversal_batch_metrics"] for sample in player]
            ) / 1024**3,
            "q_train_rows": replay.train_size, "q_validation_rows": replay.validation_size,
            "q_ready": fitter.ready,
        })
        q_fit_iterations = config.get("q_fit_iterations")
        if q_fit_due(progress, config):
            fit_start = time.perf_counter()
            fit_result = fitter.fit(replay, steps=config["q_fit_steps"])
            if q_fit_iterations:
                progress["next_q_fit_iteration"] = next_q_fit_iteration(
                    trainer.iteration, q_fit_iterations
                )
            else:
                progress["next_q_fit_s"] = (
                    progress["measured_training_s"] + 60 * config["q_fit_minutes"]
                )
            install_q(trainer, fitter, run_dir)
            append_jsonl(run_dir / "q_fit.jsonl", {
                "utc": utc(), "iteration": trainer.iteration,
                "measured_training_min": progress["measured_training_s"] / 60,
                "cumulative_sampled_claim_edges": progress["cumulative_sampled_claim_edges"],
                "q_fit_iterations": q_fit_iterations,
                "fit_s": time.perf_counter() - fit_start, **fit_result,
            })
        save_current_observer(trainer, run_dir, progress)
        iteration_cadence = config.get("snapshot_iterations", 0)
        snapshot_due = ((trainer.iteration % iteration_cadence == 0
                         or trainer.iteration == config.get("first_snapshot_iteration")) if iteration_cadence
                        else progress["measured_training_s"] >= progress["next_snapshot_s"])
        if snapshot_due:
            label = f"{trainer.iteration:08d}i" if iteration_cadence else schedule_snapshot(progress, config)
            progress["pending_snapshot"] = label
            if config.get("edge_target"):
                save_checkpoint(trainer, run_dir, progress, replay, fitter, controller)
                last_saved_iteration = trainer.iteration
                atomic_json(run_dir / "summary.json", {"status": "fitting_o4", **progress, "updated_utc": utc()})
            save_snapshot(trainer, run_dir, progress, config)
            atomic_json(run_dir / "summary.json", {
                "status": "running", **progress, "updated_utc": utc(),
            })
            print(f"[snapshot] {label} iter={trainer.iteration}", flush=True)
        if progress["measured_training_s"] >= progress["next_checkpoint_s"]:
            progress["next_checkpoint_s"] += 60 * config["checkpoint_minutes"]
            if not save_progress_if_checkpoint_current(trainer, run_dir, progress, last_saved_iteration, config):
                save_checkpoint(trainer, run_dir, progress, replay, fitter, controller)
                last_saved_iteration = trainer.iteration
            print(f"[checkpoint] iter={trainer.iteration} train={progress['measured_training_s']/60:.1f}m", flush=True)
        if trainer.iteration % (5 if config.get("edge_target") else 100) == 0:
            atomic_json(run_dir / "summary.json", {
                "status": "running", **progress, "updated_utc": utc(),
            })
            print(f"[train] min={progress['measured_training_s']/60:.2f} "
                  f"iter={trainer.iteration} roots={counts} lr={rates_used} "
                  f"edges={result['action_sampling']['claim_edge_fraction']:.3f}", flush=True)
    if args.snapshot_on_stop and progress["measured_training_s"] > 0:
        label = f"{round(progress['measured_training_s'] / 60):04d}m"
        progress["pending_snapshot"] = label
        save_snapshot(trainer, run_dir, progress, config)
    if not save_progress_if_checkpoint_current(trainer, run_dir, progress, last_saved_iteration, config):
        save_checkpoint(trainer, run_dir, progress, replay, fitter, controller)
    atomic_json(run_dir / "summary.json", {
        "status": ("paused" if stopped[0] or (run_dir / "PAUSE").exists() else
                   "block_complete" if config.get("edge_target") and
                   progress["measured_training_s"] < config["edge_run_minutes"] * 60 else "target_reached"),
        **progress, "updated_utc": utc(),
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--k-start", type=int, default=1024)
    parser.add_argument("--k-end", type=int, default=4096)
    parser.add_argument("--ramp-iterations", type=int, default=20000)
    parser.add_argument("--traversal-batch-size", type=int, default=1024)
    parser.add_argument("--traversal-batch-override", type=int)
    parser.add_argument("--adaptive-traversal-batch", action="store_true")
    parser.add_argument("--q-record-limit-override", type=int)
    parser.add_argument("--snapshot-minutes", type=float, default=30)
    parser.add_argument("--snapshot-iterations", type=int, default=0)
    parser.add_argument("--first-snapshot-iteration", type=int, default=0)
    parser.add_argument("--q-priority-count", type=int, default=0)
    parser.add_argument("--compressed-checkpoint", action="store_true")
    parser.add_argument("--checkpoint-format", choices=("gzip", "zstd"), default="gzip")
    parser.add_argument("--snapshot-cadence-minutes", type=float, default=None,
                        help="Override snapshot timing on resume without changing the training recipe")
    parser.add_argument("--checkpoint-minutes", type=float, default=60)
    parser.add_argument("--q-fit-minutes", type=float, default=5)
    parser.add_argument("--q-fit-iterations", type=int, default=None,
                        help="Fit Q every N iterations; defaults to 100M intended edges "
                             "when --edge-target is set, otherwise uses --q-fit-minutes")
    parser.add_argument("--q-fit-steps", type=int, default=200)
    parser.add_argument("--o4-steps", type=int, default=5000)
    parser.add_argument("--o4-batch", type=int, default=16384)
    parser.add_argument("--max-iterations", type=int, default=0)
    parser.add_argument("--stop-training-minutes", type=float, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--regret-lr-mode", choices=("adaptive", "fixed"), default="adaptive")
    parser.add_argument("--regret-fixed-lr", type=float, default=None)
    parser.add_argument("--snapshot-schedule-minutes", type=float, nargs="*", default=[])
    parser.add_argument("--fork-from", type=Path)
    parser.add_argument("--snapshot-on-stop", action="store_true")
    parser.add_argument("--action-schedule", type=int, nargs="+")
    parser.add_argument("--suffix-repeats", type=int, choices=(1, 2), default=1)
    parser.add_argument("--call-averaging-opportunities", type=int, default=0)
    parser.add_argument("--call-averaging-row-cap", type=int, default=65_536)
    parser.add_argument("--call-averaging-cache-size", type=int, default=0)
    parser.add_argument("--action-fraction", type=float)
    parser.add_argument("--action-min-claims", type=int, default=2)
    parser.add_argument("--regret-train-steps", type=int, default=24)
    parser.add_argument("--regret-batch-size", type=int, default=4096)
    parser.add_argument("--strategy-train-steps", type=int, default=6)
    parser.add_argument("--inference-amp-dtype", choices=("bfloat16",))
    parser.add_argument("--matmul-precision", choices=("highest", "high"), default="highest")
    parser.add_argument("--regret-record-weighting", choices=("inverse_path", "unit", "sqrt"), default="inverse_path")
    parser.add_argument("--edge-target", type=int, default=0)
    parser.add_argument("--edge-max-k", type=int, default=32768)
    parser.add_argument("--edge-record-fraction", type=float, default=0.8)
    parser.add_argument("--edge-run-minutes", type=float, default=120)
    args = parser.parse_args()
    if args.traversal_batch_override is not None and args.traversal_batch_override <= 0:
        parser.error("Traversal batch override must be positive")
    if args.q_record_limit_override is not None and args.q_record_limit_override <= 0:
        parser.error("Q record limit override must be positive")
    if args.q_fit_iterations is not None and args.q_fit_iterations <= 0:
        parser.error("Q fitting iteration cadence must be positive")
    if args.snapshot_iterations < 0 or args.compressed_checkpoint and not args.snapshot_iterations:
        parser.error("Compressed checkpoints require an iteration snapshot cadence")
    if args.first_snapshot_iteration < 0 or (args.first_snapshot_iteration and
            (not args.snapshot_iterations or args.first_snapshot_iteration >= args.snapshot_iterations)):
        parser.error("First snapshot must precede the periodic iteration snapshot")
    if args.q_priority_count < 0 or args.q_priority_count > 7:
        parser.error("Q priority count must be between 0 and 7")
    if args.checkpoint_format == "zstd" and not args.compressed_checkpoint:
        parser.error("Zstd checkpoints require --compressed-checkpoint")
    if args.edge_target < 0 or args.edge_max_k < 64 or not 0 < args.edge_record_fraction <= 1:
        parser.error("Invalid edge budget settings")
    if args.action_schedule and min(args.action_schedule) <= 0:
        parser.error("Action caps must be positive")
    if min(args.call_averaging_opportunities, args.call_averaging_cache_size) < 0 or args.call_averaging_row_cap <= 0:
        parser.error("Invalid CALL averaging settings")
    if args.action_fraction is not None and (args.action_schedule or not 0 < args.action_fraction <= 1):
        parser.error("Action fraction must be in (0, 1] and cannot be combined with a schedule")
    if min(args.action_min_claims, args.regret_train_steps, args.regret_batch_size,
           args.strategy_train_steps) <= 0:
        parser.error("Claim floor and regret fitting steps must be positive")
    if args.smoke and args.k_start == 1024 and args.k_end == 4096:
        args.k_start = 1
        args.k_end = 1
        args.traversal_batch_size = min(args.traversal_batch_size, 32)
    if min(args.k_start, args.k_end, args.ramp_iterations, args.traversal_batch_size,
           args.snapshot_minutes, args.checkpoint_minutes, args.q_fit_minutes,
           args.q_fit_steps, args.o4_steps, args.o4_batch) <= 0:
        parser.error("Training and fit parameters must be positive")
    if args.k_end < args.k_start or args.max_iterations < 0 or args.stop_training_minutes < 0:
        parser.error("Invalid root or stopping schedule")
    if args.regret_lr_mode == "fixed" and (args.regret_fixed_lr is None
                                             or not 0 < args.regret_fixed_lr <= 1e-3):
        parser.error("Fixed regret LR must be in (0, 1e-3]")
    if args.regret_lr_mode == "adaptive" and args.regret_fixed_lr is not None:
        parser.error("--regret-fixed-lr requires --regret-lr-mode fixed")
    torch.set_float32_matmul_precision(args.matmul_precision)
    if any(minutes <= 0 for minutes in args.snapshot_schedule_minutes) or any(
        right <= left for left, right in zip(args.snapshot_schedule_minutes,
                                             args.snapshot_schedule_minutes[1:])
    ):
        parser.error("Snapshot schedule must be positive and strictly increasing")
    if args.snapshot_schedule_minutes and args.snapshot_minutes <= 0:
        parser.error("Snapshot continuation interval must be positive")
    run(args)


if __name__ == "__main__":
    main()
