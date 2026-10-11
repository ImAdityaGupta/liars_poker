#!/usr/bin/env python3
"""Benchmark a wider regret network on a trained 30-claim policy without saving it."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch import nn

from liars_poker.algo.deep_cfr_plus import DeepCFRPlusTrainer
from liars_poker.algo.regret_readers import NetworkRegretReader
from liars_poker.policies.neural import NeuralMLP


def widen_model(model: NeuralMLP, width: int) -> NeuralMLP:
    layers = [layer for layer in model.net if isinstance(layer, nn.Linear)]
    if len(layers) != 3 or max(layers[0].out_features, layers[1].out_features) > width:
        raise ValueError("Expected a two-hidden-layer regret network no wider than requested")
    widened = NeuralMLP(layers[0].in_features, layers[-1].out_features, (width, width))
    widened = widened.to(next(model.parameters()).device)
    with torch.no_grad():
        for source, target in zip(layers, (layer for layer in widened.net if isinstance(layer, nn.Linear))):
            target.weight.zero_()
            target.bias.zero_()
            target.weight[:source.out_features, :source.in_features].copy_(source.weight)
            target.bias[:source.out_features].copy_(source.bias)
    return widened


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--roots", type=int, default=16384)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.width, args.batch, args.roots) <= 0 or args.iterations < 2:
        parser.error("Width, batch, and roots must be positive; at least two iterations are needed")
    active = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits",
    ], text=True).splitlines()
    if any(pid.strip().isdigit() and int(pid.strip()) != os.getpid() for pid in active):
        parser.error("GPU is busy")

    torch.set_num_threads(2)
    trainer = DeepCFRPlusTrainer.load_checkpoint(args.checkpoint, device="cuda")
    old_models = trainer.regret_nets
    new_models = [widen_model(model, args.width) for model in old_models]
    with torch.inference_mode():
        features = torch.randn(128, trainer.encoder.input_dim, device="cuda")
        max_difference = max(
            (old(features) - new(features)).abs().max().item()
            for old, new in zip(old_models, new_models)
        )
    if max_difference > 1e-3:
        raise RuntimeError(f"Widening changed the current policy: {max_difference}")
    trainer.regret_nets = new_models
    trainer.regret_reader = NetworkRegretReader(new_models, trainer._forward)
    trainer.regret_optimizers = [trainer._make_optimizer(model) for model in new_models]
    trainer.regret_hidden_sizes = (args.width, args.width)
    trainer.traversal_batch_size = args.batch
    del old_models
    gc.collect()
    torch.cuda.empty_cache()

    samples = []
    for index in range(args.iterations):
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        result = trainer.run_iteration(traversals_per_player=args.roots)
        torch.cuda.synchronize()
        samples.append({
            "index": index + 1,
            "iteration_s": time.perf_counter() - started,
            "traversal_s": result["timing"]["traversal_s"],
            "regret_fit_s": result["timing"]["regret_training_s"],
            "strategy_fit_s": result["timing"]["strategy_training_s"],
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "new_regret_records": result["new_regret_records"],
        })
        print(json.dumps(samples[-1]), flush=True)
    report = {
        "checkpoint": str(args.checkpoint),
        "device": torch.cuda.get_device_name(),
        "regret_width": args.width,
        "traversal_batch": args.batch,
        "roots_per_player": args.roots,
        "initial_max_output_difference": max_difference,
        "samples": samples,
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"status": "complete", "output": str(args.output), "batch": args.batch}), flush=True)


if __name__ == "__main__":
    main()
