"""Solve one tabular opening-game meta iteration from saved payoff columns."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor
from liars_poker.serialization import load_policy
from scripts.solve_cfr69_opening_game import objective, solve


def run(args):
    if not args.table:
        raise ValueError("At least one payoff table is required")
    names = [item.split("=", 1)[0] for item in args.table]
    paths = [Path(item.split("=", 1)[1]) for item in args.table]
    if len(set(names)) != len(names):
        raise ValueError("Payoff option names must be unique")
    policy_obj, spec = load_policy(str(args.base))
    solver = BatchedLimitedBestResponse(policy_obj, depth=1)
    deal_weights = np.asarray([
        [adjustment_factor(spec, (), first) * adjustment_factor(spec, first, second)
         for second in solver.hands] for first in solver.hands], dtype=np.float64)
    pairs = np.argwhere(deal_weights > 0)
    probabilities = deal_weights[pairs[:, 0], pairs[:, 1]]
    probabilities /= probabilities.sum()
    chance = np.zeros((solver.n, solver.n), dtype=np.float64)
    chance[pairs[:, 0], pairs[:, 1]] = probabilities
    blueprint = np.asarray(solver._probs(0)[:, 1:], dtype=np.float64)
    blueprint /= blueprint.sum(axis=1, keepdims=True)
    columns = []
    for name, path in zip(names, paths):
        value = np.load(path, mmap_mode="r")
        if value.shape != (solver.k, solver.n, solver.n):
            raise ValueError(f"{name} has shape {value.shape}")
        value = np.asarray(value, dtype=np.float64)
        if not np.isfinite(value[:, chance > 0]).all():
            raise ValueError(f"{name} has non-finite values on legal deals")
        columns.append(np.where(chance[None, :, :] > 0, value, 0.0))
    values = np.stack(columns, axis=-1)
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    checkpoints = (args.iterations,)
    solved = solve(values, chance, blueprint, args.iterations, checkpoints)
    opening_policy, _ = solved[args.iterations]
    menu_value, reply = objective(opening_policy, values, chance)
    tv = 0.5 * np.sum(chance.sum(axis=1)[:, None]
                       * np.abs(opening_policy - blueprint))
    np.save(args.output / "opening_policy.npy", opening_policy.astype(np.float32))
    summary = {
        "meta_iteration": args.meta_iteration,
        "options": names,
        "iterations": args.iterations,
        "solve_seconds": time.perf_counter() - started,
        "menu_value_p1": menu_value,
        "menu_reply_option_counts": {
            name: int(np.sum(reply == index)) for index, name in enumerate(names)},
        "opening_total_variation_from_blueprint": float(tv),
        "opening_policy_path": str(args.output / "opening_policy.npy"),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2),
                                                  encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--table", action="append", default=[],
                        help="Named table in NAME=PATH form; order defines menu order")
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--meta-iteration", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
