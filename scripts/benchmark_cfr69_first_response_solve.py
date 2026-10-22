"""Time the existing tabular multivalue solver at a first-response root.

Payoffs are synthetic and this does not evaluate policy strength. It isolates
the cost of CFR+ once local Monte Carlo leaf means have been supplied.
"""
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
from scripts.solve_cfr69_opening_game import solve


def main(args):
    torch.set_num_threads(1)
    policy, spec = load_policy(str(args.base))
    br = BatchedLimitedBestResponse(policy, depth=1)
    opening = np.load(args.opening_policy)
    deal = np.asarray([
        [adjustment_factor(spec, (), h1) * adjustment_factor(spec, h1, h2)
         for h2 in br.hands] for h1 in br.hands
    ], dtype=np.float64)
    chance = deal * opening[:, args.c, None]
    zero_p22_hands = chance.sum(axis=1) == 0
    # The opening-game solver divides each P1 row by its chance mass. Give
    # unreachable P22 hands negligible legal deal mass for this timing-only run.
    chance[zero_p22_hands] = deal[zero_p22_hands] * 1e-300
    chance /= chance.sum()
    history = (1 << args.c) | (1 << args.r)
    # Network columns: CALL is 0, raise to claim a is a+1.
    actions = [0] + [a + 1 for a in range(args.r + 1, br.k)]
    blueprint = np.asarray(br._probs(history)[:, actions], dtype=np.float64)
    blueprint /= blueprint.sum(axis=1, keepdims=True)
    rng = np.random.default_rng(args.seed)
    n_actions = len(actions)
    n_hands = len(br.hands)
    max_menu = max(args.menu_sizes)
    values = rng.uniform(-1.0, 1.0,
                         size=(n_actions, n_hands, n_hands, max_menu))
    # If P1 calls P2's raise, P1 wins exactly when the raise was false.
    call = np.where(br.truth[args.r], -1.0, 1.0)
    values[0] = call[:, :, None]
    output = {"c": args.c, "r": args.r, "n_actions": n_actions,
              "n_hands": n_hands, "chance_nonzero_pairs": int(np.count_nonzero(chance)),
              "zero_p22_hands": int(zero_p22_hands.sum()),
              "negligible_mass_for_unreachable_hands": True,
              "synthetic_payoffs": True, "timings": []}
    for menu in args.menu_sizes:
        for iterations in args.iterations:
            start = time.perf_counter()
            solve(values[..., :menu], chance, blueprint,
                  iterations, (iterations,))
            seconds = time.perf_counter() - start
            row = {"menu_size": menu, "iterations": iterations,
                   "seconds": seconds,
                   "seconds_per_iteration": seconds / iterations}
            output["timings"].append(row)
            print(json.dumps(row), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--opening-policy", type=Path, required=True)
    parser.add_argument("--c", type=int, required=True)
    parser.add_argument("--r", type=int, required=True)
    parser.add_argument("--menu-sizes", type=int, nargs="+", default=[4, 8, 16])
    parser.add_argument("--iterations", type=int, nargs="+", default=[100, 500])
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
