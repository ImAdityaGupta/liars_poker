"""Score one saved 30-claim policy with the stratified depth-one responder."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import sys
import time
import types

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.modules.setdefault("fcntl", types.ModuleType("fcntl"))

from evaluate_cfr_plus_30_precise import evaluate_seat
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.serialization import load_policy


def score_shard(policy_path: str, output: str, shard: int, sweeps: int) -> tuple[int, float]:
    import torch

    torch.set_num_threads(1)
    destination = Path(output) / "shards" / f"{shard:03d}.npz"
    if destination.exists():
        with np.load(destination) as saved:
            if int(saved["sweeps"]) != sweeps:
                raise ValueError(f"Saved shard {shard} has a different sweep count")
        return shard, 0.0
    started = time.perf_counter()
    policy, _ = load_policy(policy_path)
    solver = BatchedLimitedBestResponse(policy, depth=1, epsilon=1e-4, cache_size=100_000)
    seat0 = evaluate_seat(solver, 0, shard, sweeps)
    seat1 = evaluate_seat(solver, 1, shard, sweeps)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staged = destination.with_suffix(".tmp")
    with staged.open("wb") as handle:
        np.savez_compressed(handle, seat0=seat0, seat1=seat1, shard=shard, sweeps=sweeps)
    os.replace(staged, destination)
    return shard, time.perf_counter() - started


def mean_and_se(values: np.ndarray) -> tuple[float, float]:
    return float(values.mean()), float(values.std(ddof=1) / math.sqrt(len(values)))


def summarize(output: Path, shards: int, depth_two: Path | None) -> dict:
    scores = [[], []]
    paired = [[], []]
    for shard in range(shards):
        path = output / "shards" / f"{shard:03d}.npz"
        if not path.exists():
            continue
        try:
            with np.load(path) as values:
                seat0 = values["seat0"].astype(np.float64)
                seat1 = values["seat1"].astype(np.float64)
        except PermissionError:
            continue
        scores[0].append(seat0)
        scores[1].append(seat1)
        if depth_two is not None:
            other = depth_two / f"{shard:03d}.npz"
            if other.exists():
                with np.load(other) as values:
                    if len(values["seat0"]) == len(seat0) and len(values["seat1"]) == len(seat1):
                        paired[0].append(seat0 - values["seat0"])
                        paired[1].append(seat1 - values["seat1"])
    if not all(scores):
        return {"completed_shards": 0}
    first, first_se = mean_and_se(np.concatenate(scores[0]))
    second, second_se = mean_and_se(np.concatenate(scores[1]))
    result = {
        "method": "stratified_terminal_belief_depth_one_call_leaf",
        "depth": 1,
        "epsilon": 1e-4,
        "completed_shards": len(scores[0]),
        "sweeps_per_seat": sum(map(len, scores[0])),
        "p_first": first,
        "p_second": second,
        "discovered_exploitability": first + second - 1,
        "half_width_95": 1.96 * math.hypot(first_se, second_se),
    }
    if paired[0]:
        first_gain, first_gain_se = mean_and_se(np.concatenate(paired[0]))
        second_gain, second_gain_se = mean_and_se(np.concatenate(paired[1]))
        result["paired_depth_one_minus_depth_two"] = {
            "shards": len(paired[0]), "difference": first_gain + second_gain,
            "half_width_95": 1.96 * math.hypot(first_gain_se, second_gain_se),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--depth-two-shards", type=Path)
    parser.add_argument("--shards", type=int, default=30)
    parser.add_argument("--sweeps", type=int, default=58)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        futures = [workers.submit(score_shard, str(args.policy), str(args.output),
                                  shard, args.sweeps) for shard in range(args.shards)]
        for future in as_completed(futures):
            shard, elapsed = future.result()
            result = summarize(args.output, args.shards, args.depth_two_shards)
            (args.output / "summary.json").write_text(json.dumps(result, indent=2))
            print(f"shard={shard} elapsed={elapsed:.1f}s "
                  f"done={result['completed_shards']}/{args.shards} "
                  f"score={result.get('discovered_exploitability')}", flush=True)
    result = summarize(args.output, args.shards, args.depth_two_shards)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
