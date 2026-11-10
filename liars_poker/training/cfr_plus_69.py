"""69-claim game specification and neural CFR+ training recipe.

The script chooses runtime schedules and persists checkpoints; this module owns
trainer construction and the config schema used by those checkpoints. The
defaults below are historical, not the strongest observed late configuration.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.core import GameSpec


SPEC = GameSpec(
    ranks=6, suits=4, hand_size=4,
    claim_kinds=("RankHigh", "Pair", "TwoPair", "Trips", "FullHouse", "Quads"),
    suit_symmetry=True,
)


# Archived late reference: D8M, best O4 snapshot at iteration 42,752
# (depth-one CALL discovered exploitability about 0.084). This was a fork of
# D4M at iteration 38,500, NOT a recipe validated from scratch. The source
# manifest is artifacts/cfr69_mainline_selection_20261022/checkpoints/
# D8M_46336_sidecars/manifest.json; the playable policy is in
# artifacts/cfr69_plateau_D8M_42752i/average_policy/.
#
# action_schedule=[69, 8, 8] means full/8/8/... own-claim expansion: the
# first entry is ignored by traverser_action_full_first=True. CALL is separate.
# One highest-regret claim is always included; the other slots are sampled.
# edge_target=8_000_000 intended own-claim edges per iteration; roots were
# adjusted by the edge controller, not fixed at a constant K.
# regret_record_weighting="unit", regret_lr_mode="fixed",
# regret_fixed_lr=3e-4, regret_train_steps=120, regret_batch_size=4096,
# strategy_train_steps=30, q_fit_iterations=12 (about 100M intended edges).
# regret_target_mode="aggregate_then_clip", regret_accumulation_mode="cumulative",
# regret_reach_mode="none", q_hidden_size=256; Q was a baseline, not a selector.
# O4: warm frozen-reservoir refit, 5000 steps/player, batch 16384.
# Network widths: regret (2048, 2048), strategy (1024, 1024); replay
# capacities: 8M per player for both regret and strategy.
#
# Keep this reference separate from settings(): the best policy inherited
# earlier smaller-update training, so applying these values from iteration 0
# is an untested experiment.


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
        # Entry zero is bypassed by full-first; this default is full/2/2/...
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
        GameSpec.from_dict(config["spec"]) if "spec" in config else SPEC,
        device=config.get("device", "cuda"), seed=config["seed"],
        regret_hidden_sizes=tuple(config.get("regret_hidden_sizes", (2048, 2048))),
        strategy_hidden_sizes=tuple(config.get("strategy_hidden_sizes", (1024, 1024))),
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
        traverser_action_priority_count=config.get("action_priority_count", 1), traverser_action_sample_mode="random",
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
    if config.get('hybrid_prefix_moves'):
        if config['hybrid_prefix_moves'] != 4:
            raise ValueError('Only a four-move hybrid prefix is supported')
        from liars_poker.training.hybrid_prefix import HybridPrefix
        trainer.hybrid_p2 = HybridPrefix(trainer.spec, trainer.device)
    return trainer


def default_q_fit_iterations(edge_target: int) -> int:
    if edge_target <= 0:
        raise ValueError("Intended edge target must be positive")
    return max(1, round(100_000_000 / edge_target))


def d8m_settings(spec: GameSpec) -> dict:
    """Explicit late-reference settings, not a validated from-scratch schedule."""
    return {
        "spec": spec.to_dict(), "regret_record_weighting": "unit",
        "regret_lr_mode": "fixed", "regret_fixed_lr": 3e-4,
        "regret_train_steps": 120, "strategy_train_steps": 30,
        "action_schedule": [1, 8, 8], "edge_target": 8_000_000,
        "q_fit_iterations": default_q_fit_iterations(8_000_000),
        "edge_total_roots": True, "edge_control_interval": 5,
        "root_weights": [1, 1], "snapshot_iterations": 125,
        "regret_buffer_capacity": 8_000_000, "strategy_buffer_capacity": 8_000_000,
        "regret_hidden_sizes": [2048, 2048], "strategy_hidden_sizes": [1024, 1024],
        "regret_batch_size": 4096, "o4_steps": 5000, "o4_batch": 16384,
    }


def experiment_settings(args: argparse.Namespace) -> dict:
    """Load explicit experiment overrides without changing historical defaults."""
    config = settings(args)
    path = getattr(args, "config", None)
    if path is None:
        return config
    overrides = json.loads(Path(path).read_text(encoding="utf-8"))
    spec = GameSpec.from_dict(overrides["spec"])
    if overrides.get("recipe") == "d8m":
        config.update(d8m_settings(spec))
    elif overrides.get("recipe") is not None:
        raise ValueError("Unknown recipe; supported reference is d8m")
    allowed = set(config) | {
        "recipe", "device", "root_weights", "q_fit_batch_size", "edge_total_roots",
        "q_fit_iterations", "edge_control_interval", "edge_schedule",
        "edge_target", "edge_max_k", "edge_record_fraction", "edge_run_minutes",
        "snapshot_iterations", "first_snapshot_iteration", "compressed_checkpoint",
        "checkpoint_format", "regret_fixed_lr", "regret_lr_mode", "adaptive_traversal_batch", "hybrid_prefix_moves",
    }
    unknown = set(overrides) - allowed
    if unknown:
        raise ValueError(f"Unknown experiment settings: {sorted(unknown)}")
    config.update(overrides)
    config["spec"] = spec.to_dict()
    config.setdefault("edge_max_k", args.edge_max_k)
    config.setdefault("edge_record_fraction", args.edge_record_fraction)
    config.setdefault("edge_run_minutes", args.edge_run_minutes)
    config.setdefault("device", "cuda")
    if config.get("edge_target") and "q_fit_iterations" not in overrides:
        config["q_fit_iterations"] = default_q_fit_iterations(config["edge_target"])
    config["q_fit_tracks_edge_schedule"] = "q_fit_iterations" not in overrides
    if spec.asymmetric_hands and "root_weights" not in overrides:
        raise ValueError("Specify root_weights explicitly for unequal hands; no inherited 1:4 allocation")
    if "root_weights" in config:
        weights = config["root_weights"]
        if len(weights) != 2 or any(not math.isfinite(value) or value <= 0 for value in weights):
            raise ValueError("root_weights must contain two positive finite values")
        config["edge_total_roots"] = True
        if not config.get("edge_target"):
            raise ValueError("Explicit root weights require a positive edge_target")
    for key in ("regret_train_steps", "strategy_train_steps", "regret_batch_size",
                "regret_buffer_capacity", "strategy_buffer_capacity", "traversal_batch_size",
                "q_record_limit_per_layer", "q_hidden_size", "q_fit_steps", "o4_steps", "o4_batch",
                "k_start", "k_end", "ramp_iterations", "edge_max_k", "edge_control_interval",
                "q_fit_iterations", "q_fit_batch_size"):
        if key in config and (isinstance(config[key], bool) or not isinstance(config[key], int) or config[key] <= 0):
            raise ValueError(f"{key} must be a positive integer")
    if config["device"] != "cpu" and not config["device"].startswith("cuda"):
        raise ValueError("Experiment device must be cpu or cuda")
    if config.get("regret_lr_mode") == "fixed":
        rate = config.get("regret_fixed_lr")
        if rate is None or not math.isfinite(rate) or rate <= 0:
            raise ValueError("Fixed regret LR must be positive and finite")
    if not 0 < config["edge_record_fraction"] <= 1:
        raise ValueError("Invalid regret record capacity fraction")
    for key in ("snapshot_minutes", "checkpoint_minutes", "q_fit_minutes"):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")
    for key in ("snapshot_iterations", "first_snapshot_iteration", "edge_target"):
        if key in config and (isinstance(config[key], bool) or not isinstance(config[key], int) or config[key] < 0):
            raise ValueError(f"{key} must be a nonnegative integer")
    if config.get("first_snapshot_iteration", 0) and not 0 < config["first_snapshot_iteration"] < config.get("snapshot_iterations", 0):
        raise ValueError("First snapshot must precede the regular iteration cadence")
    if config.get("compressed_checkpoint") and not config.get("snapshot_iterations"):
        raise ValueError("Compressed checkpoints require an iteration snapshot cadence")
    if config.get("checkpoint_format", "gzip") not in ("gzip", "zstd"):
        raise ValueError("Invalid checkpoint format")
    if config.get("checkpoint_format") == "zstd" and not config.get("compressed_checkpoint"):
        raise ValueError("Zstd checkpoints require compressed_checkpoint=true")
    if config.get("regret_record_weighting", "inverse_path") not in ("unit", "inverse_path", "sqrt"):
        raise ValueError("Invalid regret-record weighting")
    if config.get("regret_lr_mode") not in ("fixed", "adaptive"):
        raise ValueError("Invalid regret LR mode")
    for key, supported in (("regret_target_mode", "aggregate_then_clip"),
                           ("regret_accumulation_mode", "cumulative"), ("regret_reach_mode", "none")):
        if config[key] != supported:
            raise ValueError(f"This experiment factory requires {key}={supported}")
    for key in ("regret_hidden_sizes", "strategy_hidden_sizes"):
        if not config[key] or any(not isinstance(value, int) or value < 1 for value in config[key]):
            raise ValueError(f"Invalid {key}")
    if config["action_schedule"] is not None and (not config["action_schedule"] or any(
            not isinstance(value, int) or value < 1 for value in config["action_schedule"])):
        raise ValueError("Action schedule must contain positive claim caps")
    if config.get("edge_schedule") and not config.get("edge_target"):
        raise ValueError("An edge schedule requires an initial edge target")
    if "root_weights" in config and min(config["k_start"], config["edge_max_k"]) < 2:
        raise ValueError("The root budget must fit both players")
    previous = -1
    for stage in config.get("edge_schedule", []):
        if (set(stage) != {"iteration", "edge_target"} or
                any(isinstance(value, bool) or not isinstance(value, int) for value in stage.values()) or
                stage["iteration"] <= previous or stage["edge_target"] <= 0):
            raise ValueError("edge_schedule requires increasing iteration/positive edge_target pairs")
        previous = stage["iteration"]
    return config


def scheduled_edge_target(config: dict, iteration: int) -> int:
    target = config["edge_target"]
    for stage in config.get("edge_schedule", []):
        if iteration < stage["iteration"]:
            break
        target = stage["edge_target"]
    return target


def q_fit_cadence(config: dict, target: int) -> int | None:
    if config.get("edge_schedule") and config.get("q_fit_tracks_edge_schedule"):
        return default_q_fit_iterations(target)
    return config.get("q_fit_iterations")
