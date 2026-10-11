#!/usr/bin/env python3
"""Audit cheap opponent-hand sampling for 30-claim call-value targets."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor
from liars_poker.core import generate_deck, possible_starting_hands
from liars_poker.env import resolve_call_winner, rules_for_spec
from liars_poker.infoset import CALL
from liars_poker.serialization import load_policy


SAMPLE_COUNTS = (1, 2, 4, 8, 16, 35)


def sampled_histories(policy, spec, rng: np.random.Generator, games: int,
                      force_raises_until: int = 0, min_depth: int = 1) -> list[dict]:
    rules = rules_for_spec(spec)
    deck = generate_deck(spec)
    events = []
    for _ in range(games):
        draw = rng.choice(len(deck), size=2 * spec.hand_size, replace=False)
        hands = (
            tuple(sorted(deck[int(index)] for index in draw[:spec.hand_size])),
            tuple(sorted(deck[int(index)] for index in draw[spec.hand_size:])),
        )
        history = ()
        while True:
            actor = len(history) % 2
            legal = rules.legal_actions_from_last(history[-1] if history else None)
            probabilities = policy._legal_probs(
                pid=actor, hand=hands[actor], history=history, legal=legal,
            )
            if len(history) < force_raises_until and CALL in legal and len(legal) > 1:
                probabilities = probabilities.copy()
                probabilities[legal.index(CALL)] = 0
            action = int(rng.choice(legal, p=probabilities / probabilities.sum()))
            if action == CALL:
                break
            history += (action,)
            if len(history) >= min_depth:
                events.append({
                    "observer_hand": hands[1 - actor],
                    "claimant_hand": hands[actor],
                    "claimant": actor,
                    "history": history,
                })
            if len(history) == len(rules.claims):
                break
    return events


def likelihood_vector(policy, spec, hands, actor: int, prefix: tuple[int, ...],
                      action: int) -> np.ndarray:
    legal = rules_for_spec(spec).legal_actions_from_last(prefix[-1] if prefix else None)
    features = torch.from_numpy(policy.encoder.encode_hands(hands, prefix)).to(policy.device)
    columns = [0 if choice == CALL else choice + 1 for choice in legal]
    with torch.inference_mode():
        logits = policy._model(actor)(features)[:, columns]
        probabilities = torch.softmax(logits, dim=1)[:, legal.index(action)]
    return probabilities.cpu().numpy().astype(np.float64)


def call_truth(spec, observer_hand, claimant: int, claimant_hands, claim: int) -> np.ndarray:
    winning_seat = "P1" if claimant == 1 else "P2"
    outcome = []
    for candidate in claimant_hands:
        hands = (candidate, observer_hand) if claimant == 0 else (observer_hand, candidate)
        outcome.append(resolve_call_winner(spec, (claim, CALL), *hands) == winning_seat)
    return np.asarray(outcome, dtype=np.float64)


def evaluate_policy(label: str, path: Path, *, games: int, max_events: int,
                    repeats: int, seed: int, force_raises_until: int,
                    min_depth: int) -> dict:
    started = time.perf_counter()
    policy, spec = load_policy(str(path))
    if len(rules_for_spec(spec).claims) != 30:
        raise ValueError(f"Expected 30 claims: {path}")
    if policy.__class__.__name__ != "NeuralPolicy":
        raise TypeError(f"Expected a saved average NeuralPolicy: {path}")
    rng = np.random.default_rng(seed)
    hands = possible_starting_hands(spec)
    hand_ids = {hand: index for index, hand in enumerate(hands)}
    prior_matrix = np.asarray([
        [adjustment_factor(spec, observer, candidate) for candidate in hands]
        for observer in hands
    ], dtype=np.float64)
    prior_matrix /= prior_matrix.sum(axis=1, keepdims=True)
    all_events = sampled_histories(policy, spec, rng, games,
                                   force_raises_until=force_raises_until,
                                   min_depth=min_depth)
    if not all_events:
        raise ValueError("No qualifying claim events; increase --games or lower --min-depth")
    selected = rng.choice(len(all_events), size=min(max_events, len(all_events)), replace=False)
    likelihood_cache = {}
    error_by_count = {count: [] for count in SAMPLE_COUNTS}
    stratified_error_by_count = {count: [] for count in SAMPLE_COUNTS if count >= 2}
    ess_by_count = {count: [] for count in SAMPLE_COUNTS}
    posterior_values = []
    posterior_ess = []
    posterior_entropy = []
    depths = []
    claimant_decision_counts = []
    actual_outcomes = []
    deterministic_call_events = 0
    processed = 0

    for event_index in selected:
        event = all_events[int(event_index)]
        observer_hand = event["observer_hand"]
        claimant = event["claimant"]
        history = event["history"]
        prior = prior_matrix[hand_ids[observer_hand]]
        log_likelihood = np.zeros(len(hands), dtype=np.float64)
        claimant_decisions = 0
        for position in range(claimant, len(history), 2):
            prefix = history[:position]
            action = history[position]
            cache_key = (claimant, prefix, action)
            if cache_key not in likelihood_cache:
                likelihood_cache[cache_key] = likelihood_vector(
                    policy, spec, hands, claimant, prefix, action,
                )
            log_likelihood += np.log(likelihood_cache[cache_key].clip(min=1e-30))
            claimant_decisions += 1
        likelihood = np.exp(log_likelihood - log_likelihood.max())
        posterior = prior * likelihood
        posterior /= posterior.sum()
        truth = call_truth(spec, observer_hand, claimant, hands, history[-1])
        exact_value = float(posterior @ truth)
        false_hand_ids = np.flatnonzero(truth > 0.5)
        true_hand_ids = np.flatnonzero(truth < 0.5)
        false_prior_mass = float(prior[false_hand_ids].sum())
        true_prior_mass = float(prior[true_hand_ids].sum())
        if min(false_prior_mass, true_prior_mass) == 0:
            deterministic_call_events += 1
        posterior_values.append(exact_value)
        posterior_ess.append(float(1.0 / (posterior @ posterior)))
        posterior_entropy.append(float(-np.sum(posterior * np.log(posterior.clip(min=1e-30)))))
        depths.append(len(history))
        claimant_decision_counts.append(claimant_decisions)
        actual_outcomes.append(float(truth[hand_ids[event["claimant_hand"]]]))
        if processed < 5 and not np.isclose(prior.sum(), 1.0):
            raise AssertionError("Prior did not normalize")

        for count in SAMPLE_COUNTS:
            choices = rng.choice(len(hands), size=(repeats, count), p=prior)
            sample_log_likelihood = log_likelihood[choices]
            weights = np.exp(sample_log_likelihood - sample_log_likelihood.max(axis=1, keepdims=True))
            total = weights.sum(axis=1)
            estimates = (weights * truth[choices]).sum(axis=1) / total
            errors = estimates - exact_value
            error_by_count[count].extend(errors.tolist())
            ess_by_count[count].extend(((total * total) / (weights * weights).sum(axis=1)).tolist())
            if count >= 2:
                if min(false_prior_mass, true_prior_mass) == 0:
                    stratified_error_by_count[count].extend([0.0] * repeats)
                else:
                    false_choices = rng.choice(
                        false_hand_ids, size=(repeats, count // 2),
                        p=prior[false_hand_ids] / false_prior_mass,
                    )
                    true_choices = rng.choice(
                        true_hand_ids, size=(repeats, count - count // 2),
                        p=prior[true_hand_ids] / true_prior_mass,
                    )
                    scaling = np.maximum(log_likelihood[false_choices].max(axis=1),
                                         log_likelihood[true_choices].max(axis=1))
                    false_evidence = false_prior_mass * np.exp(
                        log_likelihood[false_choices] - scaling[:, None]
                    ).mean(axis=1)
                    true_evidence = true_prior_mass * np.exp(
                        log_likelihood[true_choices] - scaling[:, None]
                    ).mean(axis=1)
                    estimate = false_evidence / (false_evidence + true_evidence)
                    stratified_error_by_count[count].extend((estimate - exact_value).tolist())
        processed += 1

    call_values = np.asarray(posterior_values)
    actual = np.asarray(actual_outcomes)
    methods = {}
    stratified_methods = {}
    for count in SAMPLE_COUNTS:
        errors = np.asarray(error_by_count[count])
        methods[str(count)] = {
            "bias": float(errors.mean()),
            "rmse": float(np.sqrt(np.mean(errors * errors))),
            "mean_absolute_error": float(np.mean(np.abs(errors))),
            "p90_absolute_error": float(np.quantile(np.abs(errors), 0.9)),
            "mean_importance_ess": float(np.mean(ess_by_count[count])),
            "nominal_policy_rows_per_event": float(count * np.mean(claimant_decision_counts)),
        }
        if count >= 2:
            stratified_errors = np.asarray(stratified_error_by_count[count])
            stratified_methods[str(count)] = {
                "bias": float(stratified_errors.mean()),
                "rmse": float(np.sqrt(np.mean(stratified_errors * stratified_errors))),
                "mean_absolute_error": float(np.mean(np.abs(stratified_errors))),
                "p90_absolute_error": float(np.quantile(np.abs(stratified_errors), 0.9)),
            }
    return {
        "label": label,
        "policy_path": str(path),
        "seed": seed,
        "games": games,
        "sampled_claim_events": len(all_events),
        "evaluated_events": len(selected),
        "repeats_per_event": repeats,
        "force_raises_until": force_raises_until,
        "min_depth": min_depth,
        "deterministic_call_fraction": deterministic_call_events / len(selected),
        "events_by_claim_depth": dict(sorted(Counter(depths).items())),
        "mean_claim_depth": float(np.mean(depths)),
        "mean_exact_call_value": float(call_values.mean()),
        "mean_posterior_ess_out_of_35": float(np.mean(posterior_ess)),
        "mean_posterior_entropy": float(np.mean(posterior_entropy)),
        "actual_deal_mean_error": (float(np.mean(actual - call_values))
                                   if force_raises_until == 0 else None),
        "actual_deal_rmse": (float(np.sqrt(np.mean((actual - call_values) ** 2)))
                             if force_raises_until == 0 else None),
        "ideal_posterior_sample_rmse": {
            str(count): float(np.sqrt(np.mean(call_values * (1 - call_values) / count)))
            for count in SAMPLE_COUNTS
        },
        "unique_all_hand_policy_queries": len(likelihood_cache),
        "methods": methods,
        "stratified_methods": stratified_methods,
        "wall_seconds": time.perf_counter() - started,
    }


def plot_results(rows: list[dict], output: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    for row_index, row in enumerate(rows):
        counts = np.asarray(SAMPLE_COUNTS)
        rmse = [row["methods"][str(count)]["rmse"] for count in counts]
        bias = [row["methods"][str(count)]["bias"] for count in counts]
        stratified_counts = counts[1:]
        stratified_rmse = [row["stratified_methods"][str(count)]["rmse"] for count in stratified_counts]
        stratified_bias = [row["stratified_methods"][str(count)]["bias"] for count in stratified_counts]
        axes[0].plot(counts, rmse, marker="o", label=f"{row['label']} prior")
        axes[0].plot(stratified_counts, stratified_rmse, marker="s", linestyle="--",
                     label=f"{row['label']} claim-stratified")
        axes[1].plot(counts, bias, marker="o", label=f"{row['label']} prior")
        axes[1].plot(stratified_counts, stratified_bias, marker="s", linestyle="--",
                     label=f"{row['label']} claim-stratified")
        if row["actual_deal_rmse"] is not None:
            axes[0].axhline(row["actual_deal_rmse"], alpha=0.4, linestyle=":",
                            label="one dealt hand" if row_index == 0 else None)
    axes[0].set_ylabel("RMSE versus exact call value")
    axes[1].set_ylabel("Mean signed error versus exact call value")
    for axis in axes:
        axis.set_xlabel("Opponent hands sampled per event")
        axis.set_xscale("log", base=2)
        axis.set_xticks(SAMPLE_COUNTS, labels=SAMPLE_COUNTS)
        axis.grid(True, alpha=0.25)
        axis.legend()
    axes[1].axhline(0, color="black", linewidth=0.8)
    figure.suptitle("30-claim call values; hands sampled with replacement (35 is not exhaustive)")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", action="append", required=True, help="LABEL=POLICY_DIR; repeat for more policies")
    parser.add_argument("--games", type=int, default=600)
    parser.add_argument("--max-events", type=int, default=400)
    parser.add_argument("--repeats", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261008)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--force-raises-until", type=int, default=0)
    parser.add_argument("--min-depth", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    args = parser.parse_args()
    if min(args.games, args.max_events, args.repeats, args.threads, args.min_depth) <= 0:
        parser.error("games, max-events, repeats and threads must be positive")
    if args.force_raises_until < 0:
        parser.error("force-raises-until cannot be negative")
    torch.set_num_threads(args.threads)
    rows = []
    for entry in args.policy:
        if "=" not in entry:
            parser.error("Each --policy must be LABEL=POLICY_DIR")
        label, raw_path = entry.split("=", 1)
        row = evaluate_policy(label, Path(raw_path), games=args.games,
                              max_events=args.max_events, repeats=args.repeats, seed=args.seed,
                              force_raises_until=args.force_raises_until,
                              min_depth=args.min_depth)
        rows.append(row)
        print(f"{label}: {row['evaluated_events']} events, {row['wall_seconds']:.1f}s", flush=True)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    plot_results(rows, args.figure)


if __name__ == "__main__":
    main()
