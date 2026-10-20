#!/usr/bin/env python3
"""Measure remote O4 transfer and fitting without changing a live trainer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def prepare(args: argparse.Namespace) -> None:
    torch.set_num_threads(2)
    args.root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    config = state["config"]
    sizes = []
    buffers = []
    for original in state["strategy_buffers"]:
        tensor_bytes = sum(original[key].numel() * original[key].element_size()
                           for key in ("features", "targets", "legal_masks", "weights"))
        sizes.append({"rows": original["size"], "tensor_bytes": tensor_bytes,
                      "bytes_per_row": tensor_bytes / original["size"],
                      "input_dim": original["input_dim"], "action_dim": original["action_dim"]})
        count = min(args.rows, original["size"])
        subset = {**original, "capacity": count, "size": count}
        indices = torch.linspace(0, original["size"] - 1, count).long()
        for key in ("features", "targets", "legal_masks", "weights"):
            subset[key] = original[key].index_select(0, indices).clone()
        buffers.append(subset)
    frozen = {
        "spec": state["spec"], "strategy_hidden_sizes": config["strategy_hidden_sizes"],
        "iteration": state["iteration"],
        "measured_training_min": state["experiment_progress"]["measured_training_s"] / 60,
        "strategy_nets": state["strategy_nets"],
        "strategy_optimizers": state["strategy_optimizers"],
        "strategy_buffers": buffers,
        "claim_probability_features": config.get("claim_probability_features", False),
    }
    destination = args.root / "representative_input.pt"
    torch.save(frozen, destination)
    result = {"source": str(args.checkpoint), "full_buffers": sizes,
              "full_tensor_bytes": sum(item["tensor_bytes"] for item in sizes),
              "pilot_rows_per_player": args.rows, "pilot_bytes": destination.stat().st_size,
              "prepare_s": time.perf_counter() - started}
    write_json(args.root / "input_metrics.json", result)
    print(json.dumps(result), flush=True)


def transfer(args: argparse.Namespace) -> None:
    remote = f"root@{args.host}"
    started = time.perf_counter()
    subprocess.run([
        "ssh", "-i", str(args.key), "-o", "BatchMode=yes", "-o", "ConnectTimeout=12",
        "-p", str(args.port), remote, f"mkdir -p '{args.remote_root}'",
    ], check=True, timeout=60)
    setup_s = time.perf_counter() - started
    started = time.perf_counter()
    source = args.root / "representative_input.pt"
    subprocess.run([
        "scp", "-i", str(args.key), "-o", "BatchMode=yes", "-o", "ConnectTimeout=12",
        "-P", str(args.port), str(source), str(args.root / "input_metrics.json"),
        f"{remote}:{args.remote_root}/",
    ], check=True, timeout=180)
    elapsed = time.perf_counter() - started
    metrics = json.loads((args.root / "input_metrics.json").read_text(encoding="utf-8"))
    result = {"setup_s": setup_s, "transfer_s": elapsed, "bytes": source.stat().st_size,
              "effective_mib_s": source.stat().st_size / 1024**2 / elapsed,
              "estimated_full_transfer_s": elapsed * metrics["full_tensor_bytes"] / source.stat().st_size}
    write_json(args.root / "transfer_metrics.json", result)
    print(json.dumps(result), flush=True)


def fit(args: argparse.Namespace) -> None:
    from scripts.run_cfr_plus_18_neural_o4_cpu import fit_one

    if not torch.cuda.is_available():
        raise RuntimeError("The O4 pilot requires the evaluator's idle GPU")
    metrics = []
    for steps in (20, 200):
        directory = args.root / f"{steps:04d}m"
        directory.mkdir(exist_ok=True)
        input_path = directory / "FIT_INPUT.pt"
        shutil.copyfile(args.root / "representative_input.pt", input_path)
        torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        fit_one(input_path, steps, 16384, 2, device="cuda")
        torch.cuda.synchronize()
        ready = json.loads((directory / "READY.json").read_text(encoding="utf-8"))
        metrics.append({"steps_per_player": steps, "wall_s": time.perf_counter() - started,
                        "fit_s": ready["fit_s"],
                        "gpu_peak_gib": torch.cuda.max_memory_allocated() / 1024**3})
        write_json(args.root / "fit_metrics.json", {"gpu": torch.cuda.get_device_name(), "fits": metrics})
    seconds_per_pair_step = (metrics[1]["fit_s"] - metrics[0]["fit_s"]) / 180
    result = {"gpu": torch.cuda.get_device_name(), "fits": metrics,
              "seconds_per_pair_step": seconds_per_pair_step,
              "estimated_5000_steps_per_player_s": metrics[0]["fit_s"] + 4980 * seconds_per_pair_step,
              "note": "Full-reservoir loading and validation add overhead beyond this representative-row pilot."}
    write_json(args.root / "fit_metrics.json", result)
    print(json.dumps(result), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "transfer", "fit"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--key", type=Path)
    parser.add_argument("--remote-root")
    args = parser.parse_args()
    {"prepare": prepare, "transfer": transfer, "fit": fit}[args.mode](args)


if __name__ == "__main__":
    main()
