#!/usr/bin/env python3
"""Profile a trained 30-claim traversal policy without saving trainer state."""
from __future__ import annotations

import argparse
import json
import random
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.algo.neural_cfr_plus_gpu import GPUDeepCFRPlusTraverser
from liars_poker.policies.neural_regret import NeuralRegretMatchingPolicy
from liars_poker.serialization import load_policy
from scripts.reservoir_skip_ahead import skip_ahead_source_rows
from scripts.run_cfr_plus_30_5090 import SPEC, make_trainer


def timed_run(traverser: GPUDeepCFRPlusTraverser, player: int, batch: int,
              *, commit_records: bool) -> float:
    torch.cuda.synchronize()
    started = time.perf_counter()
    traverser.run_traversals(player, batch, commit_records=commit_records)
    torch.cuda.synchronize()
    return time.perf_counter() - started


def timed_record_kind(traverser: GPUDeepCFRPlusTraverser, player: int,
                      batch: int, kind: str,
                      strategy_sampler: str = "current") -> tuple[float, float]:
    trainer = traverser.trainer
    original_add = trainer._add_device_records
    buffers = trainer.strategy_buffers if kind == "strategy" else trainer.regret_buffers
    reservoir_add_s = 0.0
    original_add_many = []
    sampler_rngs = {}

    def skip_ahead_add_many(buffer, features, targets, legal_masks, weights, rng=None):
        count = int(len(features))
        room = min(count, buffer.capacity - buffer.size)
        if room:
            stop = buffer.size + room
            buffer.features[buffer.size:stop].copy_(features[:room].to("cpu"))
            buffer.targets[buffer.size:stop].copy_(targets[:room].to("cpu"))
            buffer.legal_masks[buffer.size:stop].copy_(legal_masks[:room].to("cpu"))
            if torch.is_tensor(weights):
                buffer.weights[buffer.size:stop].copy_(weights[:room].to("cpu"))
            else:
                buffer.weights[buffer.size:stop].fill_(float(weights))
            buffer.size = stop
            buffer.seen += room
        remaining = count - room
        if not remaining:
            return
        random_source = sampler_rngs.setdefault(id(buffer), random.Random(9200 + player))
        slots, sources = skip_ahead_source_rows(
            buffer.seen, buffer.capacity, remaining, random_source
        )
        buffer.seen += remaining
        if not len(slots):
            return
        unique_slots, reverse_first = np.unique(slots[::-1], return_index=True)
        last_sources = sources[len(sources) - 1 - reverse_first]
        source_indices = torch.as_tensor(last_sources + room, device=features.device)
        slots_cpu = torch.as_tensor(unique_slots, dtype=torch.long)
        buffer.features[slots_cpu] = features.index_select(0, source_indices).to("cpu")
        buffer.targets[slots_cpu] = targets.index_select(0, source_indices).to("cpu")
        buffer.legal_masks[slots_cpu] = legal_masks.index_select(0, source_indices).to("cpu")
        if torch.is_tensor(weights):
            buffer.weights[slots_cpu] = weights.index_select(0, source_indices).to("cpu")
        else:
            buffer.weights[slots_cpu].fill_(float(weights))

    if kind == "strategy":
        for buffer in buffers:
            original = buffer.add_many

            def timed_add_many(*args, original=original, buffer=buffer, **kwargs):
                nonlocal reservoir_add_s
                started = time.perf_counter()
                if strategy_sampler == "skip_ahead":
                    result = skip_ahead_add_many(buffer, *args, **kwargs)
                else:
                    result = original(*args, **kwargs)
                reservoir_add_s += time.perf_counter() - started
                return result

            buffer.add_many = timed_add_many
            original_add_many.append((buffer, original))

    def filtered_add(training_buffer, *args, **kwargs):
        if any(training_buffer is buffer for buffer in buffers):
            return original_add(training_buffer, *args, **kwargs)
        return None

    trainer._add_device_records = filtered_add
    try:
        elapsed = timed_run(traverser, player, batch, commit_records=True)
        return elapsed, reservoir_add_s
    finally:
        trainer._add_device_records = original_add
        for buffer, original in original_add_many:
            buffer.add_many = original


def compare_bfloat16_policy(traverser: GPUDeepCFRPlusTraverser, player: int,
                            batch: int, limit: int = 20_000) -> dict:
    trainer = traverser.trainer
    captured_features = []
    captured_masks = []
    captured_rows = 0
    original_strategy = traverser._regrets_and_strategy

    def capture(actor, features, legal_mask):
        nonlocal captured_rows
        if actor == player and captured_rows < limit:
            take = min(limit - captured_rows, len(features))
            captured_features.append(features[:take].detach().cpu())
            captured_masks.append(legal_mask[:take].detach().cpu())
            captured_rows += take
        return original_strategy(actor, features, legal_mask)

    traverser._regrets_and_strategy = capture
    try:
        timed_run(traverser, player, batch, commit_records=False)
    finally:
        traverser._regrets_and_strategy = original_strategy

    features = torch.cat(captured_features).to(trainer.device)
    legal = torch.cat(captured_masks).to(trainer.device)
    model = trainer.regret_nets[player]
    with torch.inference_mode():
        fp32 = model(features).float()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            mixed = model(features).float()

        def regret_strategy(values):
            positive = torch.relu(values) * legal
            totals = positive.sum(dim=1, keepdim=True)
            fallback = legal / legal.sum(dim=1, keepdim=True).clamp_min(1)
            return torch.where(totals > 0, positive / totals.clamp_min(1e-8), fallback)

        fp32_policy = regret_strategy(fp32)
        mixed_policy = regret_strategy(mixed)
        tv = 0.5 * (fp32_policy - mixed_policy).abs().sum(dim=1)
        fp32_action = fp32_policy.argmax(dim=1)
        mixed_action = mixed_policy.argmax(dim=1)
        legal_crossings = (((fp32 > 0) != (mixed > 0)) & legal).sum().item()
        legal_count = legal.sum().item()
    return {
        "player": player,
        "rows": captured_rows,
        "mean_abs_regret_error": float((fp32 - mixed).abs().mean().item()),
        "p99_abs_regret_error": float(torch.quantile((fp32 - mixed).abs().flatten(), 0.99).item()),
        "max_abs_regret_error": float((fp32 - mixed).abs().max().item()),
        "legal_sign_disagreement_fraction": float(legal_crossings / max(1, legal_count)),
        "mean_policy_total_variation": float(tv.mean().item()),
        "p95_policy_total_variation": float(torch.quantile(tv, 0.95).item()),
        "argmax_action_disagreement_fraction": float((fp32_action != mixed_action).float().mean().item()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--current-policy", type=Path)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--iteration", type=int, default=54016)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compile-models", action="store_true")
    parser.add_argument("--amp-dtype", choices=("float16", "bfloat16"))
    parser.add_argument("--strategy-reservoir-sampler",
                        choices=("current", "skip_ahead"), default="current")
    args = parser.parse_args()
    if args.batch <= 0:
        parser.error("Batch must be positive")
    if args.repeats <= 0:
        parser.error("Repeats must be positive")
    if args.checkpoint is None and args.current_policy is None:
        parser.error("Provide a checkpoint, a current policy, or both")
    active = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits",
    ], text=True).splitlines()
    if any(pid.strip().isdigit() and int(pid.strip()) != os.getpid() for pid in active):
        parser.error("GPU is busy")

    torch.set_num_threads(2)
    if args.checkpoint is None:
        trainer = make_trainer({
            "seed": 17,
            "regret_batch_size": 4096,
            "regret_train_steps": 24,
            "strategy_train_steps": 6,
            "regret_buffer_capacity": 2_000_000,
            "strategy_buffer_capacity": 8_000_000,
            "traversal_batch_size": args.batch,
        })
        trainer.iteration = args.iteration
        for buffer in trainer.strategy_buffers:
            buffer.size = buffer.capacity
            buffer.seen = 80_000_000_000
    else:
        trainer = DeepCFRPlusTrainer.load_checkpoint(args.checkpoint, device="cuda")
    trainer.compile_models = args.compile_models
    trainer.inference_amp_dtype = args.amp_dtype
    if args.current_policy is not None:
        policy, spec = load_policy(str(args.current_policy))
        if not isinstance(policy, NeuralRegretMatchingPolicy):
            parser.error("Current policy must be a neural regret-matching policy")
        if spec != trainer.spec or spec != SPEC or policy.encoder.input_dim != trainer.encoder.input_dim:
            parser.error("Current policy and checkpoint must use the same game and features")
        for target, source in zip(trainer.regret_nets, (policy.model_p1, policy.model_p2)):
            target.load_state_dict(source.state_dict())
    traverser = GPUDeepCFRPlusTraverser(trainer)
    results = []
    for player in (0, 1):
        timed_run(traverser, player, args.batch, commit_records=False)
        without_samples = []
        with_samples = []
        strategy_only_samples = []
        regret_only_samples = []
        reservoir_add_samples = []
        for _ in range(args.repeats):
            cpu_rng = torch.get_rng_state()
            gpu_rng = torch.cuda.get_rng_state()
            without_samples.append(timed_run(traverser, player, args.batch, commit_records=False))
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(gpu_rng)
            with_samples.append(timed_run(traverser, player, args.batch, commit_records=True))
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(gpu_rng)
            strategy_elapsed, reservoir_elapsed = timed_record_kind(
                traverser, player, args.batch, "strategy",
                strategy_sampler=args.strategy_reservoir_sampler,
            )
            strategy_only_samples.append(strategy_elapsed)
            reservoir_add_samples.append(reservoir_elapsed)
            torch.set_rng_state(cpu_rng)
            torch.cuda.set_rng_state(gpu_rng)
            regret_elapsed, _ = timed_record_kind(traverser, player, args.batch, "regret")
            regret_only_samples.append(regret_elapsed)
        without_records = statistics.median(without_samples)
        with_records = statistics.median(with_samples)
        model_events = []
        original_regret_values = trainer.regret_values_tensor

        def timed_regret_values(actor: int, features: torch.Tensor) -> torch.Tensor:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            values = original_regret_values(actor, features)
            end.record()
            model_events.append((start, end, int(features.shape[0])))
            return values

        trainer.regret_values_tensor = timed_regret_values
        detail = traverser.run_traversals(player, args.batch, profile=True,
                                          commit_records=False)
        trainer.regret_values_tensor = original_regret_values
        torch.cuda.synchronize()
        depths = detail.pop("depth_profile")
        detail.pop("root_values", None)
        results.append({
            "player": player,
            "batch": args.batch,
            "without_records_s": without_records,
            "with_records_s": with_records,
            "record_delta_s": with_records - without_records,
            "without_records_samples_s": without_samples,
            "with_records_samples_s": with_samples,
            "strategy_only_samples_s": strategy_only_samples,
            "regret_only_samples_s": regret_only_samples,
            "reservoir_add_samples_s": reservoir_add_samples,
            "profile_forward_s": sum(row["forward_s"] for row in depths),
            "profile_backup_s": sum(row["backup_s"] for row in depths),
            "profile_model_s": sum(start.elapsed_time(end) for start, end, _ in model_events) / 1000,
            "profile_model_rows": sum(rows for _, _, rows in model_events),
            "profile_model_calls": len(model_events),
            "depths": depths,
            **detail,
        })
    bf16_policy_comparison = None
    if args.amp_dtype == "bfloat16":
        bf16_policy_comparison = [
            compare_bfloat16_policy(traverser, player, args.batch)
            for player in (0, 1)
        ]
    report = {"checkpoint": str(args.checkpoint) if args.checkpoint else None,
              "current_policy": str(args.current_policy) if args.current_policy else None,
              "synthetic_full_reservoir": args.checkpoint is None,
              "compile_models": args.compile_models,
              "amp_dtype": args.amp_dtype,
              "strategy_reservoir_sampler": args.strategy_reservoir_sampler,
              "bfloat16_policy_comparison": bf16_policy_comparison,
              "repeats": args.repeats, "results": results}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
