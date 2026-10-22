"""Compare CPU and GPU CFR+ timing for a synthetic 69-claim response game.

The payoff tensor is synthetic. This checks arithmetic and speed, not policy
quality or guarded resolving.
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
from scripts.solve_cfr69_opening_game import objective, solve


@torch.inference_mode()
def solve_gpu(values_np, chance_np, blueprint_np, iterations, dtype):
    device = torch.device("cuda")
    values = torch.as_tensor(values_np, dtype=dtype, device=device)
    chance = torch.as_tensor(chance_np, dtype=dtype, device=device)
    policy = torch.as_tensor(blueprint_np, dtype=dtype, device=device).clone()
    action_count, hand_count, other_count, _ = values.shape
    weighted = values * chance[None, :, :, None]
    hand_mass = chance.sum(dim=1)[:, None]
    regrets = torch.zeros_like(policy)
    average = torch.zeros_like(policy)
    for t in range(1, iterations + 1):
        option_values = torch.einsum("ha,ahbk->abk", policy, weighted)
        reply = option_values.argmin(dim=2)
        selected = values.gather(
            3, reply[:, None, :, None].expand(action_count, hand_count,
                                              other_count, 1)).squeeze(3)
        action_value = torch.einsum("ahb,hb->ha", selected, chance) / hand_mass
        row_value = (policy * action_value).sum(dim=1, keepdim=True)
        regrets = (regrets + action_value - row_value).clamp_min(0)
        total = regrets.sum(dim=1, keepdim=True)
        policy = torch.where(total > 0, regrets / total.clamp_min(1e-30),
                             1.0 / action_count)
        average += t * policy
    return (average / (iterations * (iterations + 1) / 2)).cpu().numpy()


def main(args):
    torch.set_num_threads(1)
    policy_obj, spec = load_policy(str(args.base))
    br = BatchedLimitedBestResponse(policy_obj, depth=1)
    opening = np.load(args.opening_policy)
    deal = np.asarray([
        [adjustment_factor(spec, (), h1) * adjustment_factor(spec, h1, h2)
         for h2 in br.hands] for h1 in br.hands
    ], dtype=np.float64)
    chance = deal * opening[:, args.c, None]
    zero_hands = chance.sum(axis=1) == 0
    chance[zero_hands] = deal[zero_hands] * 1e-20
    chance /= chance.sum()
    history = (1 << args.c) | (1 << args.r)
    actions = [0] + [a + 1 for a in range(args.r + 1, br.k)]
    blueprint = np.asarray(br._probs(history)[:, actions], dtype=np.float64)
    blueprint /= blueprint.sum(axis=1, keepdims=True)
    rng = np.random.default_rng(args.seed)
    output = {"c": args.c, "r": args.r, "synthetic_payoffs": True,
              "negligible_mass_for_unreachable_hands": True, "timings": []}
    for menu_size in args.menu_sizes:
        values = rng.uniform(-1.0, 1.0,
                             size=(len(actions), len(br.hands), len(br.hands),
                                   menu_size))
        values[0] = np.where(br.truth[args.r], -1.0, 1.0)[:, :, None]
        # Run one warm-up pass to exclude CUDA setup from the measured solve.
        solve_gpu(values, chance, blueprint, 2, torch.float64)
        solve_gpu(values, chance, blueprint, 2, torch.float32)
        for iters in args.iterations:
            cpu_policy = None
            cpu_seconds = None
            if menu_size == args.menu_sizes[0]:
                start = time.perf_counter()
                cpu_policy = solve(values, chance, blueprint, iters, (iters,))[iters][0]
                cpu_seconds = time.perf_counter() - start
            for dtype in (torch.float64, torch.float32):
                torch.cuda.synchronize()
                start = time.perf_counter()
                gpu_policy = solve_gpu(values, chance, blueprint, iters, dtype)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - start
                score, _ = objective(gpu_policy, values, chance)
                row = {"menu_size": menu_size, "iterations": iters,
                       "dtype": str(dtype), "gpu_seconds": seconds,
                       "cpu_seconds": cpu_seconds, "gpu_objective": score}
                if cpu_policy is not None:
                    cpu_score, _ = objective(cpu_policy, values, chance)
                    row["cpu_objective"] = cpu_score
                    row["objective_abs_error"] = abs(cpu_score - score)
                    row["max_policy_abs_error"] = float(
                        np.max(np.abs(cpu_policy - gpu_policy)))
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
