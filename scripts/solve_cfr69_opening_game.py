"""Solve the sampled 69-claim opening game with one or several leaf values."""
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


def opponent_reply(policy, values, chance):
    """Best leaf option per (opening, opponent hand), never per our hand."""
    weighted = values * chance[None, :, :, None]
    option_value = np.einsum("ha,ahbk->abk", policy, weighted, optimize=True)
    return np.argmin(option_value, axis=2).astype(np.uint8)


def action_values(values, chance, reply):
    claims, n, _, _ = values.shape
    selected = values[np.arange(claims)[:, None, None],
                      np.arange(n)[None, :, None],
                      np.arange(n)[None, None, :], reply[:, None, :]]
    result = np.einsum("ahb,hb->ha", selected, chance, optimize=True)
    return result / chance.sum(axis=1)[:, None]


def objective(policy, values, chance):
    reply = opponent_reply(policy, values, chance)
    q = action_values(values, chance, reply)
    return float(np.sum(chance.sum(axis=1)[:, None] * policy * q)), reply


def solve(values, chance, blueprint, iterations, checkpoints):
    n, claims = blueprint.shape
    regrets = np.zeros((n, claims), dtype=np.float64)
    policy = blueprint.copy()
    average = np.zeros_like(policy)
    weight_total = 0.0
    snapshots = {}
    for t in range(1, iterations + 1):
        reply = opponent_reply(policy, values, chance)
        q = action_values(values, chance, reply)
        row_value = np.sum(policy * q, axis=1, keepdims=True)
        regrets = np.maximum(0.0, regrets + q - row_value)
        positive = regrets.sum(axis=1, keepdims=True)
        policy = np.divide(regrets, np.maximum(positive, 1e-30),
                           out=np.full_like(policy, 1.0 / claims), where=positive > 0)
        average += t * policy
        weight_total += t
        if t in checkpoints:
            mean_policy = average / weight_total
            robust_value, _ = objective(mean_policy, values, chance)
            snapshots[t] = (mean_policy.copy(), robust_value)
            print(json.dumps({"iteration": t, "predicted_robust_value": robust_value}),
                  flush=True)
    return snapshots


def validation(policy, reply, chance, observed, opponents, train_reps):
    """Independent fixed-policy rollout check using the held-out replicates."""
    n, reps, claims, _ = observed.shape
    scores = []
    marg = chance.sum(axis=1)
    for rep in range(train_reps, reps):
        total = 0.0
        for h0 in range(n):
            h1 = int(opponents[h0, rep])
            y = observed[h0, rep, np.arange(claims), reply[:, h1]]
            total += marg[h0] * float(np.dot(policy[h0], y))
        scores.append(total)
    scores = np.asarray(scores)
    se = float(scores.std(ddof=1) / np.sqrt(len(scores)))
    return {"mean": float(scores.mean()), "se": se,
            "ci95": [float(scores.mean() - 1.96 * se),
                     float(scores.mean() + 1.96 * se)]}


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    model_summary = json.loads((args.model / "summary.json").read_text(encoding="utf-8"))
    data_status = json.loads((args.data / "status.json").read_text(encoding="utf-8"))
    if model_summary["policy_sha256"] != data_status["policy_sha256"]:
        raise ValueError("Policy hash mismatch")
    policy_obj, spec = load_policy(str(args.base))
    solver = BatchedLimitedBestResponse(policy_obj, depth=1)
    deal_weight = np.asarray([
        [adjustment_factor(spec, (), first) * adjustment_factor(spec, first, second)
         for second in solver.hands] for first in solver.hands
    ], dtype=np.float64)
    pairs = np.argwhere(deal_weight > 0)
    pair_probability = deal_weight[pairs[:, 0], pairs[:, 1]]
    pair_probability /= pair_probability.sum()
    n, claims = solver.n, solver.k
    chance = np.zeros((n, n), dtype=np.float64)
    chance[pairs[:, 0], pairs[:, 1]] = pair_probability
    values = np.asarray(np.load(args.model / "predicted_values.npy", mmap_mode="r"),
                        dtype=np.float64)
    if values.shape != (claims, n, n, 3):
        raise ValueError(f"Value shape is {values.shape}")
    blueprint = np.asarray(solver._probs(0)[:, 1:], dtype=np.float64)
    blueprint /= blueprint.sum(axis=1, keepdims=True)
    single = np.zeros_like(blueprint)
    q_single = np.einsum("ahb,hb->ha", values[:, :, :, 0], chance, optimize=True)
    single[np.arange(n), np.argmax(q_single, axis=1)] = 1.0
    started = time.perf_counter()
    checkpoints = tuple(sorted(set(args.checkpoints)))
    solved = solve(values, chance, blueprint, max(checkpoints), checkpoints)
    observed = np.load(args.data / "values.npy", mmap_mode="r")
    opponents = np.load(args.data / "opponent_hands.npy", mmap_mode="r")
    train_reps = model_summary["train_replicates"]
    snapshot_reply = np.zeros((claims, n), dtype=np.uint8)
    arms = {"B": blueprint, "S": single}
    for iteration, (candidate, _) in solved.items():
        arms[f"M{iteration}"] = candidate
    # Predeclared conservative mixtures make an informative sensitivity check.
    best = solved[max(checkpoints)][0]
    arms["M_half"] = 0.5 * blueprint + 0.5 * best
    summary = {"source": str(args.model), "policy_sha256": data_status["policy_sha256"],
               "iterations": list(checkpoints), "solve_seconds": time.perf_counter() - started,
               "arms": {}}
    for name, candidate in arms.items():
        reply = opponent_reply(candidate, values, chance)
        robust_value, _ = objective(candidate, values, chance)
        single_value = float(np.sum(chance.sum(axis=1)[:, None] * candidate *
                                    (q_single / chance.sum(axis=1)[:, None])))
        change = 0.5 * np.sum(chance.sum(axis=1)[:, None] *
                              np.abs(candidate - blueprint))
        summary["arms"][name] = {
            "predicted_snapshot_value": single_value,
            "predicted_robust_value": robust_value,
            "validation_snapshot": validation(candidate, snapshot_reply, chance,
                                              observed, opponents, train_reps),
            "validation_best_menu_reply": validation(candidate, reply, chance,
                                                     observed, opponents, train_reps),
            "opening_total_variation_from_blueprint": float(change),
        }
        print(json.dumps({"arm": name, **summary["arms"][name]}), flush=True)
    np.savez_compressed(args.output / "opening_policies.npz", **arms)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoints", type=int, nargs="+", default=[100, 500, 2000])
    run(parser.parse_args())


if __name__ == "__main__":
    main()
