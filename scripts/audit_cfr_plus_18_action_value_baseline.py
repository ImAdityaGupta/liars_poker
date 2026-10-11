#!/usr/bin/env python3
"""Measure own-action sampling variance against exact frozen-policy values."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from liars_poker.env import resolve_call_winner
from liars_poker.infoset import CALL
from liars_poker.policies.neural import compile_neural_to_dense
from liars_poker.policies.neural_regret import NeuralRegretMatchingPolicy
from liars_poker.serialization import load_policy
from scripts.evaluate_cfr_plus_18_fit_snapshot import compile_current


def exact_continuations(policy):
    hand_count = len(policy.hands)
    pair_count = hand_count * hand_count
    hands_first = np.repeat(np.arange(hand_count), hand_count)
    hands_second = np.tile(np.arange(hand_count), hand_count)
    call_first = np.empty((policy.k, pair_count), dtype=np.float32)
    for claim in range(policy.k):
        for pair in range(pair_count):
            winner = resolve_call_winner(
                policy.spec, (claim, CALL),
                policy.hands[hands_first[pair]],
                policy.hands[hands_second[pair]],
            )
            call_first[claim, pair] = 1.0 if winner == "P1" else -1.0
    values = np.zeros((1 << policy.k, pair_count), dtype=np.float32)
    for history_id in range((1 << policy.k) - 1, -1, -1):
        actor = int(policy.popcount[history_id] & 1)
        hand_indices = hands_first if actor == 0 else hands_second
        last_claim = int(policy.last_claim[history_id])
        if last_claim >= 0:
            call_value = call_first[last_claim] * (1 if actor == 0 else -1)
            values[history_id] += policy.S[history_id, hand_indices, 0] * call_value
        for claim in range(last_claim + 1, policy.k):
            child = history_id | (1 << claim)
            values[history_id] -= policy.S[history_id, hand_indices, claim + 1] * values[child]
    return values, call_first, hands_first, hands_second


def sampled_histories(policy, pair_indices, hands_first, hands_second, rng):
    history_ids = np.zeros(len(pair_indices), dtype=np.int32)
    visited_histories = []
    visited_pairs = []
    active = np.ones(len(pair_indices), dtype=bool)
    while active.any():
        active_rows = np.flatnonzero(active)
        current_histories = history_ids[active_rows]
        current_pairs = pair_indices[active_rows]
        visited_histories.extend(current_histories.tolist())
        visited_pairs.extend(current_pairs.tolist())
        actors = policy.popcount[current_histories] & 1
        hands = np.where(actors == 0, hands_first[current_pairs], hands_second[current_pairs])
        probabilities = policy.S[current_histories, hands]
        draws = rng.random(len(active_rows))
        columns = (np.cumsum(probabilities, axis=1) < draws[:, None]).sum(axis=1)
        columns = np.minimum(columns, policy.k)
        terminal = columns == 0
        active[active_rows[terminal]] = False
        continuing = active_rows[~terminal]
        if len(continuing):
            history_ids[continuing] |= 1 << (columns[~terminal] - 1)
    return np.asarray(visited_histories), np.asarray(visited_pairs)


def features(policy, history_ids, pair_indices, hands_first, hands_second):
    first_hands = np.asarray(policy.hands, dtype=np.int16)[hands_first[pair_indices]]
    second_hands = np.asarray(policy.hands, dtype=np.int16)[hands_second[pair_indices]]
    features_array = np.zeros((len(history_ids), 2 * policy.spec.ranks + policy.k), dtype=np.float32)
    rows = np.arange(len(history_ids))
    for position in range(policy.spec.hand_size):
        features_array[rows, first_hands[:, position] - 1] += 1
        features_array[rows, policy.spec.ranks + second_hands[:, position] - 1] += 1
    bits = np.arange(policy.k, dtype=np.int32)
    features_array[:, 2 * policy.spec.ranks:] = ((history_ids[:, None] >> bits) & 1)
    return features_array


def action_values(policy, values, call_first, hands_first, hands_second,
                  history_ids, pair_indices):
    actors = policy.popcount[history_ids] & 1
    hand_indices = np.where(actors == 0, hands_first[pair_indices], hands_second[pair_indices])
    true_values = np.zeros((len(history_ids), policy.k + 1), dtype=np.float32)
    last_claims = policy.last_claim[history_ids]
    calls = last_claims >= 0
    true_values[calls, 0] = call_first[last_claims[calls], pair_indices[calls]] * (1 - 2 * actors[calls])
    for claim in range(policy.k):
        legal = last_claims < claim
        children = history_ids[legal] | (1 << claim)
        true_values[legal, claim + 1] = -values[children, pair_indices[legal]]
    probabilities = policy.S[history_ids, hand_indices]
    return true_values, probabilities, policy.legal_mask[history_ids]


def variance_summary(policy, true_values, probabilities, legal, predictions, last_claims):
    count = len(true_values)
    baseline_call = np.zeros_like(true_values)
    calls = last_claims >= 0
    baseline_call[calls] = true_values[calls, 0, None]
    total = {}
    claim_columns = np.arange(1, policy.k + 1)
    for name, baseline in (("zero", np.zeros_like(true_values)),
                           ("dealt_call", baseline_call),
                           ("learned", predictions),
                           ("oracle", true_values)):
        variance = np.zeros(count, dtype=np.float64)
        expanded = np.zeros(count, dtype=np.float64)
        for row in range(count):
            available = claim_columns[legal[row, 1:]]
            if len(available) <= 4:
                inclusion = np.ones(len(available))
                remainder = np.empty(0, dtype=np.int32)
            else:
                order = np.argsort(-probabilities[row, available], kind="stable")
                priority = available[order[:2]]
                remainder = available[order[2:]]
                inclusion = np.full(len(available), 2 / (len(available) - 2))
                inclusion[np.isin(available, priority)] = 1.0
            actual = true_values[row, available]
            estimated = baseline[row, available]
            variance[row] = np.sum(
                probabilities[row, available] ** 2 * (1 - actual ** 2) / inclusion
            )
            if len(remainder) > 2:
                residual = probabilities[row, remainder] * (
                    true_values[row, remainder] - baseline[row, remainder]
                )
                variance[row] += (
                    len(remainder) * (len(remainder) - 2) / 2
                    * np.var(residual, ddof=1)
                )
            expanded[row] = min(4, len(available))
        total[name] = {
            "mean_conditional_value_variance": float(variance.mean()),
            "mean_expanded_claims": float(expanded.mean()),
        }
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train-deals", type=int, default=8000)
    parser.add_argument("--test-deals", type=int, default=3000)
    parser.add_argument("--steps", type=int, default=1000)
    args = parser.parse_args()
    torch.set_num_threads(2)
    rng = np.random.default_rng(1729)
    started = time.perf_counter()
    neural_policy, _ = load_policy(str(args.policy_dir))
    policy = (compile_current(neural_policy) if isinstance(neural_policy, NeuralRegretMatchingPolicy)
              else compile_neural_to_dense(neural_policy, batch_size=32768))
    values, call_first, hands_first, hands_second = exact_continuations(policy)
    pair_count = len(hands_first)
    permutation = rng.permutation(pair_count)
    train_pairs = permutation[:int(0.8 * pair_count)]
    test_pairs = permutation[int(0.8 * pair_count):]
    train_histories, train_pair_indices = sampled_histories(
        policy, rng.choice(train_pairs, args.train_deals), hands_first, hands_second, rng)
    test_histories, test_pair_indices = sampled_histories(
        policy, rng.choice(test_pairs, args.test_deals), hands_first, hands_second, rng)
    train_x = torch.from_numpy(features(policy, train_histories, train_pair_indices,
                                        hands_first, hands_second))
    test_x = torch.from_numpy(features(policy, test_histories, test_pair_indices,
                                       hands_first, hands_second))
    train_y, _, train_legal = action_values(
        policy, values, call_first, hands_first, hands_second,
        train_histories, train_pair_indices)
    test_y, test_probabilities, test_legal = action_values(
        policy, values, call_first, hands_first, hands_second,
        test_histories, test_pair_indices)
    network = torch.nn.Sequential(
        torch.nn.Linear(train_x.shape[1], 256), torch.nn.ReLU(),
        torch.nn.Linear(256, 256), torch.nn.ReLU(),
        torch.nn.Linear(256, policy.k + 1),
    )
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)
    targets = torch.from_numpy(train_y)
    masks = torch.from_numpy(train_legal.astype(np.float32))
    generator = torch.Generator().manual_seed(1729)
    for step in range(args.steps):
        indices = torch.randint(len(train_x), (1024,), generator=generator)
        prediction = network(train_x[indices])
        loss = (((prediction - targets[indices]) ** 2) * masks[indices]).sum() / masks[indices].sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.inference_mode():
        predicted = torch.cat([network(batch) for batch in test_x.split(8192)]).numpy()
    error = (predicted - test_y)[test_legal]
    metrics = {
        "policy_dir": str(args.policy_dir),
        "train_deals": args.train_deals,
        "test_deals": args.test_deals,
        "train_rows": len(train_x),
        "test_rows": len(test_x),
        "train_pairs": train_pairs.tolist(),
        "test_pairs": test_pairs.tolist(),
        "steps": args.steps,
        "heldout_action_rmse": float(np.sqrt(np.mean(error ** 2))),
        "variance": variance_summary(policy, test_y, test_probabilities, test_legal,
                                     predicted, policy.last_claim[test_histories]),
        "elapsed_s": time.perf_counter() - started,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model_path = args.output.with_suffix(".pt")
    torch.save({
        "state_dict": network.state_dict(),
        "input_dim": train_x.shape[1],
        "action_dim": policy.k + 1,
    }, model_path)
    metrics["model_path"] = str(model_path)
    args.output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
