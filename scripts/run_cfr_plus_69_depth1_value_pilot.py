#!/usr/bin/env python3
"""Fit a frozen-responder continuation value and score depth-one search."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.stats import t
import torch

from liars_poker.algo.br_frozen_continuation import FrozenContinuationTrainer, FrozenValueBatchedBestResponse
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.infoset import CALL
from liars_poker.serialization import load_policy
from scripts.run_cfr_plus_18_neural_o4_cpu import atomic_json, append_jsonl, utc


def move(policy, device):
    policy.device = torch.device(device)
    for model in (policy.model_p1, policy.model_p2):
        model.to(device)
    if hasattr(policy, "action_encoder"):
        policy.action_features = policy.action_encoder.tensor(device)
    policy.eval()


def score_game(solver, responder, arm, hand, seat, uniforms, *, prefetch_before_choice=True):
    history = 0
    for decision in range(solver.k + 1):
        actor = history.bit_count() % 2
        reach = solver._reach(history, seat)
        belief = solver.blockers[hand] * reach
        mass = float(belief.sum())
        if mass <= 0:
            raise ValueError("Scoring reached an impossible posterior")
        if actor == seat:
            if arm == "fitted":
                public = tuple(claim for claim in range(solver.k) if history >> claim & 1)
                features = responder.encoder.encode(solver.hands[hand], public)
                with torch.inference_mode():
                    values = responder._model(seat).score_all_cached(
                        torch.as_tensor(features[None, :], device=responder.device),
                    ).flatten()
                    actions = solver._actions(history)
                    columns = [0 if action == CALL else action + 1 for action in actions]
                    action = actions[int(values[columns].argmax().item())]
            else:
                if prefetch_before_choice:
                    solver._prefetch(history, hand, seat)
                action = solver._choice(history, hand, seat)
            if action == CALL:
                return solver._win(history, hand, seat, seat, reach) / mass
        else:
            probabilities = solver._probs(history)
            actions = solver._actions(history)
            columns = [0 if action == CALL else action + 1 for action in actions]
            action_mass = belief @ probabilities[:, columns]
            total = float(action_mass.sum())
            pick = min(int(np.searchsorted(np.cumsum(action_mass) / total,
                                           uniforms[decision], side="right")), len(actions) - 1)
            action = actions[pick]
            if action == CALL:
                return solver._win(history, hand, seat, actor,
                                   reach * probabilities[:, 0]) / float(action_mass[pick])
        history |= 1 << action
    raise RuntimeError("Game exceeded the number of legal claims")


def estimate(rows):
    values = np.asarray(rows, dtype=np.float64)
    count = len(values)
    if count == 0:
        return None
    seats = values.mean(axis=0)
    discovered = float(seats.sum() - 1)
    half = (float(t.ppf(0.975, count - 1) *
                  np.sqrt(values.var(axis=0, ddof=1).sum() / count)) if count > 1 else None)
    return {"games_per_seat": count, "p_first": float(seats[0]), "p_second": float(seats[1]),
            "exploitability_estimate": discovered,
            "low": discovered - half if half is not None else None,
            "high": discovered + half if half is not None else None}


def paired_difference(first, second):
    differences = np.asarray(first) - np.asarray(second)
    count = len(differences)
    center = float(differences.mean(axis=0).sum())
    half = (float(t.ppf(0.975, count - 1) *
                  np.sqrt(differences.var(axis=0, ddof=1).sum() / count)) if count > 1 else None)
    return {"mean": center, "low": center - half if half is not None else None,
            "high": center + half if half is not None else None}


def run(args):
    import resource

    if not torch.cuda.is_available():
        raise RuntimeError("Run this pilot on the evaluator GPU")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    target, spec = load_policy(args.target)
    responder, responder_spec = load_policy(args.responder)
    if responder_spec != spec or len(target.encoder.rules.claims) != 69:
        raise ValueError("This pilot requires the matching 69-claim policies")
    move(target, "cuda")
    move(responder, "cuda")
    trainer = FrozenContinuationTrainer(target, responder, device="cuda", seed=args.seed)
    validation = []
    saved_rng = trainer.generator.get_state()
    trainer.generator.manual_seed(args.seed + 100_000)
    for seat in (0, 1):
        samples = [trainer.collect_values(seat, 1024) for _ in range(8)]
        validation.append((torch.cat([sample[0] for sample in samples]),
                           torch.cat([sample[1] for sample in samples])))
    trainer.generator.set_state(saved_rng)
    atomic_json(args.output / "manifest.json", {
        "target": args.target, "responder": args.responder, "spec": spec.to_json(),
        "seed": args.seed, "fit_minutes": args.fit_minutes, "games_per_seat": args.games,
        "evaluation_budget_s": args.eval_budget_seconds, "value_hidden_sizes": [512, 512],
        "replay_capacity_per_seat": 500_000, "fit_batch": 4096, "fit_steps_per_iteration": 50,
        "prefix_epsilon": 0.4, "cut_probability": 0.35,
        "created_utc": utc(), "gpu": torch.cuda.get_device_name(),
    })
    started = time.perf_counter()
    iteration = 0
    next_save = 60.0
    while time.perf_counter() - started < args.fit_minutes * 60:
        iteration += 1
        record = {"iteration": iteration, "roles": []}
        for seat in (0, 1):
            collect_start = time.perf_counter()
            features, returns = trainer.collect_values(seat, 1024)
            trainer.add_values(seat, features, returns)
            collect_s = time.perf_counter() - collect_start
            fraction = min(1.0, (time.perf_counter() - started) / (args.fit_minutes * 60))
            lr = 1e-4 + 0.5 * 9e-4 * (1 + math.cos(math.pi * fraction))
            fit_start = time.perf_counter()
            loss = trainer.fit_values(seat, learning_rate=lr)
            record["roles"].append({"rows": len(features), "collect_s": collect_s,
                                    "fit_s": time.perf_counter() - fit_start, "loss": loss,
                                    "buffer_size": trainer.value_buffers[seat].size, "lr": lr})
        elapsed = time.perf_counter() - started
        record["elapsed_s"] = elapsed
        append_jsonl(args.output / "training.jsonl", record)
        if iteration % 10 == 0 or elapsed >= next_save:
            validation_metrics = []
            for seat, (features, returns) in enumerate(validation):
                with torch.inference_mode():
                    predictions = trainer.value.models[seat](features).flatten()
                    validation_metrics.append({
                        "rows": len(features), "mse": (predictions - returns).square().mean().item(),
                        "prediction_mean": predictions.mean().item(), "return_mean": returns.mean().item(),
                    })
            atomic_json(args.output / "status.json", {
                "status": "training_value", "elapsed_s": elapsed, "iteration": iteration,
                "validation": validation_metrics, "updated_utc": utc(),
                "gpu_peak_gib": torch.cuda.max_memory_allocated() / 1024**3,
            })
            print(f"[value] iter={iteration} fit_min={elapsed/60:.2f} validation={validation_metrics}", flush=True)
        if elapsed >= next_save:
            trainer.value.save(args.output / f"value_{round(next_save/60):02d}m.pt")
            next_save += 60
    trainer.value.save(args.output / "value_final.pt")
    atomic_json(args.output / "status.json", {
        "status": "initializing_search", "fit_wall_s": time.perf_counter() - started,
        "updated_utc": utc(),
    })
    solvers = {
        "fitted": BatchedLimitedBestResponse(target, depth=1, cache_size=20_000, max_batch_histories=128),
        "call": BatchedLimitedBestResponse(target, depth=1, cache_size=20_000, max_batch_histories=128),
        "value": FrozenValueBatchedBestResponse(target, trainer.value, depth=1,
                                                cache_size=20_000, max_batch_histories=128),
    }
    rows = {arm: [] for arm in solvers}
    timings = {arm: 0.0 for arm in solvers}
    random = np.random.default_rng(args.seed + 200_000)
    reference = solvers["call"]
    hand_probabilities = reference.hand_weights / reference.hand_weights.sum()
    hands = random.choice(reference.n, size=(args.games, 2), p=hand_probabilities)
    uniforms = random.random((args.games, 2, reference.k + 1))
    scoring_start = time.perf_counter()
    summary = {}
    for game in range(args.games):
        for arm, solver in solvers.items():
            before = time.perf_counter()
            result = [score_game(solver, responder, arm, int(hands[game, seat]), seat,
                                 uniforms[game, seat]) for seat in (0, 1)]
            timings[arm] += time.perf_counter() - before
            rows[arm].append(result)
            append_jsonl(args.output / "games.jsonl", {"game": game, "arm": arm,
                                                       "first": result[0], "second": result[1]})
        elapsed = time.perf_counter() - scoring_start
        summary = {
            "status": "evaluating", "games_per_seat": game + 1, "elapsed_s": elapsed,
            "scores": {arm: estimate(values) for arm, values in rows.items()},
            "value_minus_fitted": paired_difference(rows["value"], rows["fitted"]),
            "value_minus_call": paired_difference(rows["value"], rows["call"]),
            "timing_s": timings.copy(),
            "projected_evaluation_s": elapsed / (game + 1) * args.games,
            "gpu_peak_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "process_peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            "search_metrics": {arm: {"network_queries": solver.network_queries,
                                      "network_rows": solver.network_rows,
                                      "network_query_s": solver.network_query_s,
                                      "plan_nodes": solver.plan_nodes,
                                      "search_branches": solver.search_branches}
                               for arm, solver in solvers.items()},
            "updated_utc": utc(),
        }
        atomic_json(args.output / "status.json", summary)
        if (game + 1) % 10 == 0:
            print(f"[score] games_per_seat={game+1} elapsed_s={elapsed:.1f} scores={summary['scores']}", flush=True)
        if elapsed >= args.eval_budget_seconds:
            break
    summary["status"] = "complete" if len(rows["value"]) == args.games else "evaluation_budget_reached"
    summary["fit_wall_s"] = scoring_start - started
    atomic_json(args.output / "summary.json", summary)
    atomic_json(args.output / "status.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", required=True)
    parser.add_argument("--responder", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fit-minutes", type=float, default=5)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--eval-budget-seconds", type=float, default=600)
    parser.add_argument("--seed", type=int, default=73071)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / "status.json", {"status": "initializing", "updated_utc": utc()})
    try:
        run(args)
    except Exception as exc:
        atomic_json(args.output / "status.json", {"status": "failed", "error": str(exc), "updated_utc": utc()})
        raise


if __name__ == "__main__":
    main()
