#!/usr/bin/env python3
"""Bounded 69-claim GPU traversal pilot without training or checkpoint writes."""

from __future__ import annotations

import argparse
import json
import time

import torch

from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.algo.neural_cfr_plus_gpu import GPUDeepCFRPlusTraverser
from liars_poker.core import GameSpec


SPEC = GameSpec(
    ranks=6,
    suits=4,
    hand_size=4,
    claim_kinds=("RankHigh", "Pair", "TwoPair", "Trips", "FullHouse", "Quads"),
    suit_symmetry=True,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--player", type=int, choices=(0, 1), required=True)
    parser.add_argument("--roots", type=int, default=1)
    parser.add_argument("--cap", type=int)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.roots < 1 or (args.cap is not None and args.cap < 1):
        parser.error("Roots and cap must be positive")

    torch.set_num_threads(2)
    trainer = DeepCFRPlusTrainer(
        SPEC,
        device="cuda",
        seed=args.seed,
        regret_hidden_sizes=(2048, 2048),
        strategy_hidden_sizes=(512, 512),
        regret_buffer_capacity=1024,
        strategy_buffer_capacity=1024,
        validation_fraction=0.0,
        traversal_backend="gpu_native",
        traversal_batch_size=args.roots,
        traverser_action_sample_schedule=(args.cap,) if args.cap else None,
        traversal_streaming=True,
        traversal_live_row_budget=65536,
        traverser_action_chunk_size=65536,
        traversal_record_flush_size=65536,
        device_replay=True,
        fused_optimizer=True,
        amp_dtype=None,
        compile_models=False,
    )
    traverser = GPUDeepCFRPlusTraverser(trainer)
    torch.manual_seed(args.seed + 100)
    torch.cuda.manual_seed_all(args.seed + 100)
    counters = {"network_calls": 0, "network_rows": 0, "max_network_batch": 0}
    original = traverser._regrets_and_strategy
    started = time.perf_counter()
    last_report = started

    def measured_strategy(actor, features, legal_mask):
        nonlocal last_report
        rows = len(features)
        counters["network_calls"] += 1
        counters["network_rows"] += rows
        counters["max_network_batch"] = max(counters["max_network_batch"], rows)
        now = time.perf_counter()
        if now - last_report >= 5:
            print(json.dumps({
                "event": "progress",
                "player": args.player,
                "cap": args.cap,
                "elapsed_s": round(now - started, 2),
                **counters,
                "allocated_gib": round(torch.cuda.memory_allocated() / 1024**3, 2),
                "reserved_gib": round(torch.cuda.memory_reserved() / 1024**3, 2),
            }), flush=True)
            last_report = now
        return original(actor, features, legal_mask)

    traverser._regrets_and_strategy = measured_strategy
    print(json.dumps({
        "event": "start",
        "player": args.player,
        "roots": args.roots,
        "cap": args.cap,
        "seed": args.seed,
    }), flush=True)
    torch.cuda.reset_peak_memory_stats()
    result = traverser.run_traversals(
        args.player, args.roots, profile=True, commit_records=False,
    )
    torch.cuda.synchronize()
    print(json.dumps({
        "event": "complete",
        "player": args.player,
        "roots": args.roots,
        "cap": args.cap,
        "elapsed_s": round(time.perf_counter() - started, 3),
        **counters,
        "regret_records": result["regret_records"],
        "strategy_records": result["strategy_records"],
        "sampled_claim_edges": result["sampled_claim_edges"],
        "full_claim_edges_on_reached_rows": result["full_claim_edges"],
        "peak_rows": result["peak_rows"],
        "peak_reserved_gib": round(result["peak_reserved_bytes"] / 1024**3, 3),
        "depth_profile": result["depth_profile"],
    }), flush=True)


if __name__ == "__main__":
    main()
