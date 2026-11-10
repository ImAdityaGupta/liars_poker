"""30-claim game specification and neural CFR+ training recipe.

The defaults reproduce the original 5090 run, not its best saved LR fork.
"""

from __future__ import annotations

import json

from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.core import GameSpec


SPEC = GameSpec(ranks=5, suits=4, hand_size=3,
                claim_kinds=("RankHigh", "Pair", "TwoPair", "Trips", "Quads"),
                suit_symmetry=True)


# Best exact-evaluated 30-claim policy: the O4 average at 1,110 measured
# training minutes / iteration 54,016, exact exploitability 0.01720. It was
# forked from the original run's 210-minute checkpoint (iteration 21,776):
# only the regret-fit LR changed to a constant 1e-4 from that point onward.
# Source: artifacts/cfr_plus_30_5090_archive/extracted_policies/
# cfr30_5090_export_20261007/cfr30_5090_lr1e4_fork_0210_20261006/manifest.json.
#
# The original segment used max(3e-5, 1e-3 * min(1, 1000 / (iteration + 1))) for
# regret LR. Both segments used full own-action expansion, a nominal K ramp
# from 1024 to 16384 over 24 measured training hours, and roughly 0.6K P1 /
# 2.4K P2 roots per iteration. Regret: (2048, 2048), 24 steps, batch 4096,
# 2M-record buffer/player. Strategy: (1024, 1024), 6 online steps,
# 8M-record reservoir/player. Targets: cumulative aggregate-then-clip,
# no explicit opponent reach; no CALL averaging. O4: warm 5000-step refit,
# batch 16384, every 30 measured training minutes. Seed 17.
#
# Do not set regret_lr_constant=1e-4 for a fresh run and call it a reproduction:
# that would omit the original 210-minute learning phase and checkpoint state.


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
        GameSpec.from_dict(config["spec"]) if "spec" in config else SPEC,
        device=config.get("device", "cuda"), seed=config["seed"],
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
