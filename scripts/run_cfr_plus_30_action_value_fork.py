#!/usr/bin/env python3
"""Train the shared 30-claim prefix and matched zero/Q-baseline forks."""

from __future__ import annotations

import argparse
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

from liars_poker.algo.action_value_baseline import ActionValueFitter, ActionValueReplay
from liars_poker.algo.action_risk import ActionRiskFitter
from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.env import rules_for_spec
from scripts.run_cfr_plus_18_neural_o4_cpu import (
    append_jsonl, atomic_json, freeze_input, publish_current, publish_online, utc,
)


def fit_snapshot_in_subprocess(fit_input: Path, config: dict) -> None:
    command = [
        sys.executable, "-u", "-c",
        "import sys; from pathlib import Path; "
        "from scripts.run_cfr_plus_18_neural_o4_cpu import fit_one; "
        "fit_one(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), 2, device='cuda')",
        str(fit_input), str(config["o4_steps"]), str(config["o4_batch"]),
    ]
    for attempt in range(2):
        result = subprocess.run(command, cwd=ROOT, check=False)
        if result.returncode == 0:
            return
        if attempt == 0:
            print(f"[fit] snapshot subprocess exited {result.returncode}; retrying in a fresh process",
                  flush=True)
    raise RuntimeError(f"O4 snapshot fit failed twice for {fit_input}")
from scripts.run_cfr_plus_30_5090 import SPEC, make_trainer, root_counts

SPARSE_ARMS = {"sparse_uniform", "sparse_guided"}
RISK_ARMS = {"risk", "risk2", "risk_control", "risk_decision"} | SPARSE_ARMS


def iteration_root_counts(iteration: int, config: dict) -> tuple[int, int]:
    fraction = min(1.0, iteration / config["root_ramp_iterations"])
    base = config["k_start"] + (config["k_end"] - config["k_start"]) * fraction
    nominal = max(64, round(base / 64) * 64)
    return (max(64, round(0.6 * nominal / 64) * 64),
            max(64, round(2.4 * nominal / 64) * 64))


def settings(args: argparse.Namespace) -> dict:
    config = {
        "spec": json.loads(SPEC.to_json()), "seed": 17,
        "regret_hidden_sizes": [2048, 2048], "strategy_hidden_sizes": [1024, 1024],
        "regret_train_steps": 1 if args.smoke else 24,
        "strategy_train_steps": 1 if args.smoke else 6,
        "regret_batch_size": 32 if args.smoke else 4096,
        "regret_buffer_capacity": 8192 if args.smoke else 2_000_000,
        "strategy_buffer_capacity": 8192 if args.smoke else 8_000_000,
        "traversal_batch_size": args.traversal_batch_size,
        "k_start": args.k_start, "k_end": 16384, "ramp_hours": 24,
        "snapshot_minutes": args.snapshot_minutes,
        "fork_training_minutes": args.fork_training_minutes,
        "o4_steps": args.o4_steps, "o4_batch": args.o4_batch,
        "action_schedule": None if args.full_expansion else (
            [30, 4, 2] if args.arm in SPARSE_ARMS else [30, 12, 6]
        ),
        "action_priority_count": 0 if args.full_expansion else (
            1 if args.arm in SPARSE_ARMS else 2
        ),
        "action_value_record_limit_per_layer": 128,
        "q_fit_steps": args.q_fit_steps,
        "q_fit_minutes": args.q_fit_minutes,
        "regret_lr_initial": 1e-3, "regret_lr_floor": 1e-4,
        "regret_lr_warmup_iterations": 1000,
    }
    if args.roots_by_iteration or args.arm in SPARSE_ARMS:
        config["root_ramp_iterations"] = args.root_ramp_iterations
    if args.q_hidden_size != 256:
        config["q_hidden_size"] = args.q_hidden_size
    if args.arm in RISK_ARMS:
        config.update(risk_fit_steps=args.risk_fit_steps,
                      risk_fit_minutes=args.risk_fit_minutes,
                      risk_hidden_size=args.risk_hidden_size,
                      risk_replay_capacity=100_000)
    if args.arm == "risk2":
        config["opponent_action_mode"] = "sample_two"
    return config


def save_checkpoint(trainer: DeepCFRPlusTrainer, run: Path, progress: dict,
                    replay: ActionValueReplay | None,
                    fitter: ActionValueFitter | None,
                    risk_replay: ActionValueReplay | None = None,
                    risk_fitter: ActionRiskFitter | None = None,
                    risk_generator: torch.Generator | None = None) -> None:
    final = run / "latest_checkpoint.pt"
    previous = final.stat().st_size if final.exists() else 0
    if shutil.disk_usage(run).free < max(previous, 4 * 1024**3) + 4 * 1024**3:
        raise OSError(f"Insufficient disk space for atomic checkpoint: {run}")
    staged = run / "latest_checkpoint.pt.tmp"
    try:
        state = trainer.checkpoint_dict()
        state["experiment_progress"] = dict(progress)
        state["action_value_replay"] = replay.state_dict() if replay else None
        state["action_value_fitter"] = fitter.state_dict() if fitter else None
        if risk_fitter is not None:
            state["action_risk_replay"] = risk_replay.state_dict()
            state["action_risk_fitter"] = risk_fitter.state_dict()
            state["action_risk_generator"] = risk_generator.get_state()
        torch.save(state, staged)
        os.replace(staged, final)
    finally:
        staged.unlink(missing_ok=True)
    atomic_json(run / "controller_state.json", progress)


def install_q(trainer: DeepCFRPlusTrainer, fitter: ActionValueFitter, run: Path) -> None:
    path = run / "action_value_model.pt"
    staged = run / "action_value_model.pt.tmp"
    fitter.save_inference(staged)
    os.replace(staged, path)
    mode = "learned" if fitter.ready and trainer.traverser_action_sample_schedule is not None else "none"
    model_path = str(path) if fitter.ready else None
    if (trainer.traverser_action_baseline != mode
            or trainer.action_value_model_path != model_path):
        trainer.traverser_action_baseline = mode
        trainer.action_value_model_path = model_path
        trainer._gpu_traverser = None
    elif fitter.ready and trainer._gpu_traverser is not None:
        trainer._gpu_traverser.action_value_model.load_state_dict(fitter.model.state_dict())


def install_risk(trainer: DeepCFRPlusTrainer, fitter: ActionRiskFitter,
                 generator: torch.Generator) -> None:
    active = fitter.model if fitter.ready else None
    if getattr(trainer, "action_risk_model", None) is not active:
        trainer.action_risk_model = active
        trainer._gpu_traverser = None
    trainer.action_risk_generator = generator


def save_snapshot(trainer: DeepCFRPlusTrainer, run: Path, progress: dict,
                  config: dict, replay: ActionValueReplay | None,
                  fitter: ActionValueFitter | None,
                  risk_replay: ActionValueReplay | None = None,
                  risk_fitter: ActionRiskFitter | None = None,
                  risk_generator: torch.Generator | None = None) -> None:
    label = progress["pending_snapshot"]
    if label is None:
        return
    snapshot = run / "snapshots" / label
    snapshot.mkdir(parents=True, exist_ok=True)
    publish_online(trainer, snapshot, progress)
    publish_current(trainer, snapshot, progress)
    ready = snapshot / "READY.json"
    if not ready.exists():
        fit_input = snapshot / "FIT_INPUT.pt"
        if not fit_input.exists():
            staged = snapshot / "FIT_INPUT.pt.tmp"
            freeze_input(trainer, staged, progress)
            os.replace(staged, fit_input)
        fit_snapshot_in_subprocess(fit_input, config)
    progress["pending_snapshot"] = None
    save_checkpoint(trainer, run, progress, replay, fitter,
                    risk_replay, risk_fitter, risk_generator)
    append_jsonl(run / "snapshots.jsonl", {
        "utc": utc(), "snapshot": label, "iteration": trainer.iteration,
        "measured_training_min": progress["measured_training_s"] / 60,
        "ready": str(ready),
    })


def load_run(args: argparse.Namespace, run: Path, config: dict):
    checkpoint_path = run / "latest_checkpoint.pt"
    claim_count = len(rules_for_spec(SPEC).claims)
    input_dim = 2 * SPEC.ranks + claim_count
    replay = None
    fitter = None
    risk_replay = None
    risk_fitter = None
    risk_generator = None
    if checkpoint_path.exists():
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        if manifest["settings"] != config or manifest["arm"] != args.arm:
            raise ValueError("Manifest differs from checkpoint")
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        progress = state["experiment_progress"]
        trainer = DeepCFRPlusTrainer.load_checkpoint(checkpoint_path, device="cuda")
        if state["action_value_replay"] is not None:
            replay = ActionValueReplay.from_state_dict(state["action_value_replay"])
        if state["action_value_fitter"] is not None:
            fitter = ActionValueFitter(input_dim, claim_count + 1,
                                       hidden_size=config.get("q_hidden_size", 256))
            fitter.load_state_dict(state["action_value_fitter"])
        if args.arm in RISK_ARMS:
            risk_replay = ActionValueReplay.from_state_dict(state["action_risk_replay"])
            risk_fitter = ActionRiskFitter(input_dim, claim_count + 1,
                                           hidden_size=config["risk_hidden_size"])
            risk_fitter.load_state_dict(state["action_risk_fitter"])
            risk_generator = torch.Generator(device="cuda")
            risk_generator.set_state(state["action_risk_generator"])
        del state
        if trainer.iteration != progress["iteration"]:
            raise ValueError("Trainer iteration differs from progress")
    elif args.arm == "prefix":
        if (run / "manifest.json").exists():
            raise RuntimeError("Manifest exists but checkpoint is missing")
        trainer = make_trainer(config)
        trainer.traverser_action_sample_schedule = (
            tuple(config["action_schedule"]) if config["action_schedule"] is not None else None
        )
        trainer.traverser_action_priority_count = config["action_priority_count"]
        trainer.traverser_action_sample_mode = "random"
        replay = ActionValueReplay(input_dim)
        progress = {
            "iteration": 0, "measured_training_s": 0.0,
            "next_snapshot_s": 60 * config["snapshot_minutes"],
            "next_q_fit_s": 60 * config["snapshot_minutes"],
            "pending_snapshot": None, "cumulative_roots": [0, 0],
            "wall_training_s": 0.0, "q_fit_s": 0.0,
        }
        atomic_json(run / "manifest.json", {"arm": args.arm, "settings": config,
                                            "created_utc": utc()})
        save_checkpoint(trainer, run, progress, replay, fitter)
    else:
        if args.source_checkpoint is None:
            raise ValueError("A fork requires --source-checkpoint")
        source = args.source_checkpoint.resolve(strict=True)
        state = torch.load(source, map_location="cpu", weights_only=False)
        progress = dict(state["experiment_progress"])
        if (progress["pending_snapshot"] is not None
                or progress["measured_training_s"] < config["fork_training_minutes"] * 60):
            raise ValueError("Fork source must have completed its shared prefix")
        replay = ActionValueReplay.from_state_dict(state["action_value_replay"])
        trainer = DeepCFRPlusTrainer.load_checkpoint(source, device="cuda")
        if args.arm in {"cq", "own", "recursive", "recursive512", "full_recursive"} | RISK_ARMS:
            trainer.opponent_action_value_baseline = args.arm in {
                "recursive", "recursive512", "full_recursive"
            } | RISK_ARMS
            if args.arm in SPARSE_ARMS:
                trainer.traverser_action_sample_schedule = tuple(config["action_schedule"])
                trainer.traverser_action_priority_count = config["action_priority_count"]
                trainer.traverser_action_full_first = True
                trainer._gpu_traverser = None
            trainer.opponent_action_mode = config.get("opponent_action_mode", "sample_one")
            if args.arm in {"risk2", "risk_control", "risk_decision"}:
                if (state.get("action_risk_fitter") is None
                        or state.get("action_value_fitter") is None
                        or state.get("action_risk_replay") is None):
                    raise ValueError("risk2 must fork from a checkpoint containing Q and risk state")
                fitter = ActionValueFitter(input_dim, claim_count + 1,
                                           hidden_size=config.get("q_hidden_size", 256))
                fitter.load_state_dict(state["action_value_fitter"])
                risk_replay = ActionValueReplay.from_state_dict(state["action_risk_replay"])
                risk_fitter = ActionRiskFitter(input_dim, claim_count + 1,
                                               hidden_size=config["risk_hidden_size"])
                risk_fitter.load_state_dict(state["action_risk_fitter"])
                risk_generator = torch.Generator(device="cuda")
                risk_generator.set_state(state["action_risk_generator"])
            else:
                fitter = ActionValueFitter(input_dim, claim_count + 1,
                                           hidden_size=config.get("q_hidden_size", 256))
                fit_start = time.perf_counter()
                fit_result = fitter.fit(replay, steps=config["q_fit_steps"])
                progress["q_fit_s"] += time.perf_counter() - fit_start
                progress["next_q_fit_s"] = (
                    progress["measured_training_s"] + 60 * config["q_fit_minutes"]
                )
                append_jsonl(run / "q_fit.jsonl", {"utc": utc(), "at_fork": True, **fit_result})
            install_q(trainer, fitter, run)
            if args.arm in {"risk"} | SPARSE_ARMS:
                risk_replay = ActionValueReplay(input_dim,
                                                capacity=config["risk_replay_capacity"],
                                                validation_capacity=10_000)
                risk_fitter = ActionRiskFitter(input_dim, claim_count + 1,
                                               hidden_size=config["risk_hidden_size"])
                risk_generator = torch.Generator(device="cuda").manual_seed(config["seed"] + 24_131)
                progress["risk_fit_s"] = 0.0
                progress["next_risk_fit_s"] = (
                    progress["measured_training_s"] + 60 * config["risk_fit_minutes"]
                )
        else:
            replay = None
        del state
        atomic_json(run / "manifest.json", {"arm": args.arm, "settings": config,
                                            "source": str(source), "created_utc": utc()})
        save_checkpoint(trainer, run, progress, replay, fitter,
                        risk_replay, risk_fitter, risk_generator)
    for buffer in trainer.regret_buffers:
        buffer.require_no_overwrite = args.arm != "risk2"
        buffer.uniform_reservoir = args.arm == "risk2"
    trainer.action_value_record_limit_per_layer = config["action_value_record_limit_per_layer"]
    if fitter is not None:
        install_q(trainer, fitter, run)
    if risk_fitter is not None:
        if args.arm == "sparse_uniform":
            trainer.action_risk_model = None
            trainer.action_risk_generator = risk_generator
            trainer._gpu_traverser = None
        else:
            install_risk(trainer, risk_fitter, risk_generator)
    trainer.action_risk_selection_mode = (
        "frontier" if args.arm == "sparse_guided" else
        "decision" if args.arm == "risk_decision" else "residual"
    )
    return trainer, progress, replay, fitter, risk_replay, risk_fitter, risk_generator


def run(args: argparse.Namespace) -> None:
    torch.set_num_threads(2)
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=True)
    config = settings(args)
    trainer, progress, replay, fitter, risk_replay, risk_fitter, risk_generator = load_run(args, run, config)
    if args.runtime_traversal_batch_size is not None:
        trainer.traversal_batch_size = args.runtime_traversal_batch_size
        trainer._gpu_traverser = None
    save_snapshot(trainer, run, progress, config, replay, fitter,
                  risk_replay, risk_fitter, risk_generator)
    atomic_json(run / "summary.json", {"status": "running", **progress, "updated_utc": utc()})
    stopped = [False]

    def stop_after_iteration(_signal, _frame):
        stopped[0] = True

    signal.signal(signal.SIGINT, stop_after_iteration)
    signal.signal(signal.SIGTERM, stop_after_iteration)
    while not stopped[0] and not (run / "PAUSE").exists():
        if args.max_iterations and trainer.iteration >= args.max_iterations:
            break
        if (args.stop_training_minutes is not None
                and progress["measured_training_s"] >= args.stop_training_minutes * 60):
            break
        counts = (iteration_root_counts(trainer.iteration, config)
                  if "root_ramp_iterations" in config else root_counts(progress, config))
        trainer.regret_fit_learning_rate = max(
            config["regret_lr_floor"],
            config["regret_lr_initial"] * min(
                1.0, config["regret_lr_warmup_iterations"] / (trainer.iteration + 1)
            ),
        )
        trainer._action_value_records = [] if replay is not None else None
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        result = trainer.run_iteration(traversals_per_player=counts)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        peak_allocated_gib = torch.cuda.max_memory_allocated() / 1024**3
        peak_reserved_gib = torch.cuda.max_memory_reserved() / 1024**3
        if not all(math.isfinite(float(value)) for value in result["regret_loss"] + result["strategy_loss"]):
            raise FloatingPointError("Non-finite loss; previous checkpoint remains valid")
        if replay is not None:
            replay.add(trainer._action_value_records, validation=trainer.iteration % 10 == 0)
            if risk_replay is not None:
                risk_replay.add(trainer._action_value_records,
                                validation=trainer.iteration % 10 == 0)
        trainer._action_value_records = None
        progress["iteration"] = trainer.iteration
        progress["measured_training_s"] += elapsed
        progress["wall_training_s"] += elapsed
        progress["cumulative_roots"] = [a + b for a, b in zip(progress["cumulative_roots"], counts)]
        append_jsonl(run / "training.jsonl", {
            "utc": utc(), "iteration": trainer.iteration,
            "measured_training_min": progress["measured_training_s"] / 60,
            "iteration_s": elapsed, "roots_by_player": counts,
            "cumulative_roots": progress["cumulative_roots"],
            "regret_learning_rate": trainer.regret_fit_learning_rate,
            "regret_loss": result["regret_loss"], "strategy_loss": result["strategy_loss"],
            "regret_records": result["new_regret_records"],
            "regret_buffer_sizes": result["regret_buffer_sizes"],
            "regret_records_seen": result["regret_records_seen"],
            "traversal_batch_size": trainer.traversal_batch_size,
            "action_sampling": result["action_sampling"], "timing": result["timing"],
            "gpu_peak_allocated_gib": peak_allocated_gib,
            "gpu_peak_reserved_gib": peak_reserved_gib,
            "q_train_rows": replay.train_size if replay else 0,
            "q_validation_rows": replay.validation_size if replay else 0,
            "q_ready": fitter.ready if fitter else False,
            "risk_ready": risk_fitter.ready if risk_fitter else False,
            "risk_train_rows": risk_replay.train_size if risk_replay else 0,
        })
        if fitter is not None and progress["measured_training_s"] >= progress["next_q_fit_s"]:
            fit_start = time.perf_counter()
            fit_result = fitter.fit(replay, steps=config["q_fit_steps"])
            fit_seconds = time.perf_counter() - fit_start
            progress["q_fit_s"] += fit_seconds
            progress["next_q_fit_s"] += 60 * config["q_fit_minutes"]
            install_q(trainer, fitter, run)
            if risk_replay is not None:
                risk_replay = ActionValueReplay(
                    2 * SPEC.ranks + len(rules_for_spec(SPEC).claims),
                    capacity=config["risk_replay_capacity"], validation_capacity=10_000,
                )
                risk_fitter.ready = False
                if args.arm != "sparse_uniform":
                    install_risk(trainer, risk_fitter, risk_generator)
                progress["next_risk_fit_s"] = (
                    progress["measured_training_s"] + 60 * config["risk_fit_minutes"]
                )
            append_jsonl(run / "q_fit.jsonl", {
                "utc": utc(), "iteration": trainer.iteration,
                "measured_training_min": progress["measured_training_s"] / 60,
                "fit_s": fit_seconds, **fit_result,
            })
        if (risk_fitter is not None and fitter.ready and
                progress["measured_training_s"] >= progress["next_risk_fit_s"]):
            fit_start = time.perf_counter()
            risk_result = risk_fitter.fit(
                risk_replay, fitter.model,
                steps=config["risk_fit_steps"],
            )
            fit_seconds = time.perf_counter() - fit_start
            progress["risk_fit_s"] += fit_seconds
            progress["next_risk_fit_s"] += 60 * config["risk_fit_minutes"]
            if args.arm != "sparse_uniform":
                install_risk(trainer, risk_fitter, risk_generator)
            append_jsonl(run / "risk_fit.jsonl", {
                "utc": utc(), "iteration": trainer.iteration,
                "measured_training_min": progress["measured_training_s"] / 60,
                "fit_s": fit_seconds, **risk_result,
            })
        if progress["measured_training_s"] >= progress["next_snapshot_s"]:
            label = f"{round(progress['next_snapshot_s'] / 60):04d}m"
            progress["next_snapshot_s"] += 60 * config["snapshot_minutes"]
            progress["pending_snapshot"] = label
            save_checkpoint(trainer, run, progress, replay, fitter,
                            risk_replay, risk_fitter, risk_generator)
            save_snapshot(trainer, run, progress, config, replay, fitter,
                          risk_replay, risk_fitter, risk_generator)
            print(f"[snapshot] {label} iter={trainer.iteration}", flush=True)
        if trainer.iteration % 100 == 0:
            print(f"[train] arm={args.arm} min={progress['measured_training_s'] / 60:.2f} "
                  f"iter={trainer.iteration} lr={trainer.regret_fit_learning_rate:.2g} "
                  f"edge={result['action_sampling']['claim_edge_fraction']:.3f}", flush=True)
    save_checkpoint(trainer, run, progress, replay, fitter,
                    risk_replay, risk_fitter, risk_generator)
    status = "complete" if (args.stop_training_minutes is not None
                            and progress["measured_training_s"] >= args.stop_training_minutes * 60) else "paused"
    atomic_json(run / "summary.json", {"status": status, **progress, "updated_utc": utc()})
    print(f"[summary] arm={args.arm} status={status} train_min={progress['measured_training_s']/60:.2f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("prefix", "c0", "cq", "own", "recursive", "recursive512", "full_recursive", "risk", "risk2", "risk_control", "risk_decision", "sparse_uniform", "sparse_guided"), required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--source-checkpoint", type=Path)
    parser.add_argument("--stop-training-minutes", type=float)
    parser.add_argument("--snapshot-minutes", type=float, default=30)
    parser.add_argument("--fork-training-minutes", type=float, default=30)
    parser.add_argument("--traversal-batch-size", type=int, default=1024)
    parser.add_argument("--runtime-traversal-batch-size", type=int)
    parser.add_argument("--k-start", type=int, default=1024)
    parser.add_argument("--root-ramp-iterations", type=int, default=20000)
    parser.add_argument("--roots-by-iteration", action="store_true")
    parser.add_argument("--o4-steps", type=int, default=5000)
    parser.add_argument("--o4-batch", type=int, default=16384)
    parser.add_argument("--q-fit-steps", type=int, default=200)
    parser.add_argument("--q-fit-minutes", type=float, default=5)
    parser.add_argument("--q-hidden-size", type=int, default=256)
    parser.add_argument("--risk-hidden-size", type=int, default=256)
    parser.add_argument("--risk-fit-steps", type=int, default=100)
    parser.add_argument("--risk-fit-minutes", type=float, default=1)
    parser.add_argument("--max-iterations", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--full-expansion", action="store_true")
    args = parser.parse_args()
    if args.arm == "full_recursive" and not args.full_expansion:
        parser.error("full_recursive requires --full-expansion")
    if args.full_expansion and args.arm not in {"prefix", "full_recursive"}:
        parser.error("--full-expansion is only valid for prefix and full_recursive")
    if min(args.snapshot_minutes, args.fork_training_minutes,
           args.traversal_batch_size,
           args.k_start, args.root_ramp_iterations, args.o4_steps, args.o4_batch, args.q_fit_steps,
           args.q_fit_minutes, args.q_hidden_size, args.risk_hidden_size,
           args.risk_fit_steps, args.risk_fit_minutes) <= 0:
        parser.error("All training, fit, and schedule parameters must be positive")
    if args.stop_training_minutes is not None and args.stop_training_minutes <= 0:
        parser.error("--stop-training-minutes must be positive")
    if args.runtime_traversal_batch_size is not None and args.runtime_traversal_batch_size <= 0:
        parser.error("--runtime-traversal-batch-size must be positive")
    if (args.arm == "recursive512") != (args.q_hidden_size == 512):
        parser.error("recursive512 requires --q-hidden-size 512; other arms use 256")
    if args.arm == "prefix" and args.source_checkpoint is not None:
        parser.error("The prefix does not take a source checkpoint")
    if args.arm != "prefix" and args.source_checkpoint is None:
        parser.error("A fork requires --source-checkpoint")
    run(args)


if __name__ == "__main__":
    main()
