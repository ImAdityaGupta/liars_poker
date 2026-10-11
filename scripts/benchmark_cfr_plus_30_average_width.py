#!/usr/bin/env python3
"""Measure 30-claim average-network width costs without changing a checkpoint."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch import nn

from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.policies.neural import NeuralMLP
from scripts.pilot_cfr_plus_30_wide_batch import widen_model


def require_idle_gpu() -> None:
    active = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits",
    ], text=True).splitlines()
    if any(pid.strip().isdigit() and int(pid.strip()) != os.getpid() for pid in active):
        raise RuntimeError("GPU is busy")


def benchmark_online(checkpoint: Path, width: int, batch: int,
                     roots: int, iterations: int) -> dict:
    trainer = DeepCFRPlusTrainer.load_checkpoint(checkpoint, device="cuda")
    if width != trainer.strategy_hidden_sizes[0]:
        old_models = trainer.strategy_nets
        new_models = [widen_model(model, width) for model in old_models]
        with torch.inference_mode():
            features = torch.randn(128, trainer.encoder.input_dim, device="cuda")
            difference = max(
                (old(features) - new(features)).abs().max().item()
                for old, new in zip(old_models, new_models)
            )
        if difference > 1e-3:
            raise RuntimeError(f"Widening changed average-network outputs: {difference}")
        trainer.strategy_nets = new_models
        trainer.strategy_optimizers = [trainer._make_optimizer(model) for model in new_models]
        trainer.strategy_hidden_sizes = (width, width)
        del old_models
        gc.collect()
        torch.cuda.empty_cache()
    else:
        difference = 0.0
    trainer.traversal_batch_size = batch
    samples = []
    for index in range(iterations):
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        result = trainer.run_iteration(traversals_per_player=roots)
        torch.cuda.synchronize()
        samples.append({
            "index": index + 1,
            "iteration_s": time.perf_counter() - started,
            "traversal_s": result["timing"]["traversal_s"],
            "regret_fit_s": result["timing"]["regret_training_s"],
            "average_fit_s": result["timing"]["strategy_training_s"],
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        })
    report = {
        "initial_max_output_difference": difference,
        "samples": samples,
        "mean_iteration_s_after_warmup": statistics.mean(
            sample["iteration_s"] for sample in samples[1:]
        ),
        "mean_average_fit_s_after_warmup": statistics.mean(
            sample["average_fit_s"] for sample in samples[1:]
        ),
        "max_peak_reserved_gib": max(sample["peak_reserved_gib"] for sample in samples),
    }
    del trainer
    gc.collect()
    torch.cuda.empty_cache()
    return report


def benchmark_refit(checkpoint: Path, width: int, steps: int, batch_size: int) -> dict:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    source = state["strategy_nets"][0]
    layers = [value for key, value in source.items() if key.endswith(".weight")]
    old_model = NeuralMLP(layers[0].shape[1], layers[-1].shape[0],
                          (layers[0].shape[0], layers[1].shape[0])).to("cuda")
    old_model.load_state_dict(source)
    if width == layers[0].shape[0]:
        model = old_model
    else:
        model = widen_model(old_model, width)
        del old_model
        gc.collect()
        torch.cuda.empty_cache()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    if width == layers[0].shape[0]:
        optimizer.load_state_dict(state["strategy_optimizers"][0])
    buffer = state["strategy_buffers"][0]
    size = int(buffer["size"])
    features = torch.as_tensor(buffer["features"])
    targets = torch.as_tensor(buffer["targets"])
    masks = torch.as_tensor(buffer["legal_masks"])
    weights = torch.as_tensor(buffer["weights"])
    if features.shape[1] != layers[0].shape[1]:
        raise ValueError("Checkpoint uses extended average-network features")
    torch.manual_seed(17031)
    times = []
    torch.cuda.reset_peak_memory_stats()
    model.train()
    for step in range(steps + 5):
        started = time.perf_counter()
        indices = torch.randint(size, (min(batch_size, size),))
        x = features.index_select(0, indices).to("cuda")
        y = targets.index_select(0, indices).to("cuda")
        mask = masks.index_select(0, indices).to("cuda")
        weight = weights.index_select(0, indices).to("cuda")
        weight = weight / weight.mean().clamp_min(1e-8)
        logits = model(x).masked_fill(~mask, -1e9)
        loss = (-(y * torch.log_softmax(logits, dim=1)).sum(dim=1) * weight).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
        if step >= 5:
            times.append(time.perf_counter() - started)
    return {
        "sampled_player": 0,
        "sampled_steps": steps,
        "fit_batch_size": batch_size,
        "mean_step_s": statistics.mean(times),
        "projected_two_player_5000_step_s": 10000 * statistics.mean(times),
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "buffer_size": size,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--traversal-batch", type=int, default=1024)
    parser.add_argument("--roots", type=int, default=16384)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--refit-steps", type=int, default=80)
    parser.add_argument("--refit-batch", type=int, default=16384)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.width, args.traversal_batch, args.roots, args.refit_steps,
           args.refit_batch) <= 0 or args.iterations < 2:
        parser.error("Positive settings and at least two iterations are required")
    require_idle_gpu()
    torch.set_num_threads(2)
    report = {
        "checkpoint": str(args.checkpoint),
        "device": torch.cuda.get_device_name(),
        "average_width": args.width,
        "traversal_batch": args.traversal_batch,
        "roots_per_player": args.roots,
        "online": benchmark_online(args.checkpoint, args.width,
                                   args.traversal_batch, args.roots, args.iterations),
        "refit": benchmark_refit(args.checkpoint, args.width,
                                 args.refit_steps, args.refit_batch),
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
