"""69-claim game specification and neural CFR+ training recipe.

The script chooses runtime schedules and persists checkpoints; this module owns
trainer construction and the config schema used by those checkpoints. The
defaults below are historical, not the strongest observed late configuration.
"""

from __future__ import annotations

import argparse
import json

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


def default_q_fit_iterations(edge_target: int) -> int:
    if edge_target <= 0:
        raise ValueError("Intended edge target must be positive")
    return max(1, round(100_000_000 / edge_target))
