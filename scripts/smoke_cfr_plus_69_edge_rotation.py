from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]


def train(directory, iterations):
    command = [sys.executable, "-u", "scripts/run_cfr_plus_69_sparse_adaptive.py",
               "--run-dir", str(directory), "--smoke", "--k-start", "64", "--k-end", "64",
               "--edge-target", "100000", "--action-schedule", "69", "20", "10", "2",
               "--edge-record-fraction", "0.5", "--regret-lr-mode", "fixed",
               "--regret-fixed-lr", "1e-4", "--max-iterations", str(iterations),
               "--snapshot-on-stop", "--o4-steps", "2", "--o4-batch", "128",
               "--q-fit-steps", "2", "--q-fit-minutes", "0.001", "--traversal-batch-size", "32"]
    environment = os.environ.copy()
    environment["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    subprocess.run(command, cwd=ROOT, env=environment, check=True)


def main():
    root = ROOT / "artifacts/cfr69_edge_rotation_smoke_20261014"
    if root.exists():
        raise RuntimeError("Smoke destination already exists; preserve it and select another directory")
    train(root / "continuous", 2)
    train(root / "resumed", 1)
    train(root / "resumed", 2)
    continuous = torch.load(root / "continuous/latest_checkpoint.pt", map_location="cpu", weights_only=False)
    resumed = torch.load(root / "resumed/latest_checkpoint.pt", map_location="cpu", weights_only=False)
    differences = {}
    for name in ("regret_nets", "strategy_nets"):
        differences[name] = max(float((first[key] - second[key]).abs().max())
                                for first, second in zip(continuous[name], resumed[name]) for key in first)
        if differences[name] > 1e-6:
            raise AssertionError(f"Resume changed {name}: {differences[name]}")
    if not torch.equal(continuous["torch_random_state"], resumed["torch_random_state"]):
        raise AssertionError("CPU Torch RNG differs after resume")
    if any(not torch.equal(first, second) for first, second in
           zip(continuous["torch_cuda_random_state"], resumed["torch_cuda_random_state"])):
        raise AssertionError("CUDA Torch RNG differs after resume")
    if continuous["experiment_progress"]["edge_controller"] != resumed["experiment_progress"]["edge_controller"]:
        raise AssertionError("Edge controller changed on resume")
    for directory in (root / "continuous", root / "resumed"):
        record = json.loads((directory / "training.jsonl").read_text().splitlines()[-1])
        if sum(record["sampled_claim_edges_by_player"]) != record["action_sampling"]["sampled_claim_edges"]:
            raise AssertionError("Per-player edge counters disagree")
        if not (directory / "snapshots/0000m/READY.json").exists():
            raise AssertionError("O4 smoke did not publish its policy")
    (root / "verification.json").write_text(json.dumps({"status": "passed", "maximum_weight_difference": differences}, indent=2))
    print(json.dumps({"status": "passed", "maximum_weight_difference": differences}), flush=True)


if __name__ == "__main__":
    main()
