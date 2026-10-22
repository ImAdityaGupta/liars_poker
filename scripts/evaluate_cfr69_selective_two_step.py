"""Paired P1-policy evaluation against D1 and a selective two-step P2 attacker.

At P2's first decision, rank raises by the standard depth-one counterfactual
value. Look through one further P2 decision for the best two raises, keeping
Call and the original D1 choice as fallbacks. At every later P2 decision use
the same receding depth-one responder as the existing evaluation. This is a
bounded attacker policy, not a full depth-two best response.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.serialization import load_policy
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution
from scripts.evaluate_cfr69_nested_first import load_snapshot, sample_opening
from scripts.run_cfr69_nested_table_first import write_json
from scripts.run_cfr69_guarded_first_response import OverlayResponder


class TwoStepOverlay(OverlayResponder):
    def __init__(self, policy, opening, response_rows, epsilon: float):
        self.response_rows = response_rows
        BatchedLimitedBestResponse.__init__(
            self, policy, depth=2, epsilon=epsilon,
            root_probabilities=opening, cache_size=80_000)


def load_targets(root: Path, p22: Path, baseline: np.ndarray,
                 n: int, k: int) -> dict[str, tuple[np.ndarray, dict]]:
    return {
        "pure_b": (baseline, {}),
        "p22_b": (np.load(p22).astype(np.float32), {}),
        "m02": load_snapshot(root / "solve_m02" / "snapshot_01000", n, k),
        "m07": load_snapshot(root / "solve_m07" / "snapshot_02000", n, k),
    }


def prefetch_two_step(responder: TwoStepOverlay, hid: int, hand: int,
                      claim: int, max_histories: int) -> int:
    first = hid | (1 << claim)
    responder._fetch([first])
    reach = responder._reach(first, 1)
    probabilities = responder._probs(first)
    weighted = responder.blockers[hand] * reach
    baseline = float(weighted.sum())
    needed: set[int] = set()
    for p1_action in responder._actions(first):
        if p1_action == -1:
            continue
        mass = float(weighted @ probabilities[:, p1_action + 1])
        if mass <= 0 or (baseline > 0 and mass < responder.epsilon * baseline):
            continue
        next_p2 = first | (1 << p1_action)
        needed.update(next_p2 | (1 << p2_action)
                      for p2_action in responder._actions(next_p2)
                      if p2_action != -1)
    if len(needed) > max_histories:
        return -1
    responder._fetch(list(needed))
    return len(needed)


def improved_first_choice(d1: OverlayResponder, d2: TwoStepOverlay,
                          claim: int, hand: int, top_raises: int,
                          max_histories: int) -> tuple[int, dict]:
    hid = 1 << claim
    # The standard D1 root-choice pass has already warmed these probabilities.
    actions, values = d1._depth_one_action_values(hid, hand, 1)
    best_index = int(np.argmax(values))
    best_action = int(actions[best_index])
    best_value = float(values[best_index])
    raises = [i for i, action in enumerate(actions) if action != -1]
    raises.sort(key=lambda i: values[i], reverse=True)
    tried = 0
    max_prefetch = 0
    for index in raises[:top_raises]:
        action = int(actions[index])
        prefetched = prefetch_two_step(d2, hid, hand, action, max_histories)
        if prefetched < 0:
            continue
        max_prefetch = max(max_prefetch, prefetched)
        value = d2._next_opponent(hid | (1 << action), hand, 1, 2,
                                  planning=True)
        tried += 1
        if value > best_value + 1e-12:
            best_value = float(value)
            best_action = action
    return best_action, {"searched_raises": tried,
                         "largest_prefetch": max_prefetch,
                         "changed": best_action != int(actions[best_index])}


def save_choice_cache(path: Path, choices: np.ndarray) -> None:
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as file:
        np.save(file, choices)
    os.replace(temporary, path)


def summarize(payoffs_d1: list[float], payoffs_two: list[float],
              paired: list[float], games: int) -> dict:
    n = len(payoffs_d1)
    d1 = np.asarray(payoffs_d1, dtype=np.float64)
    two = np.asarray(payoffs_two, dtype=np.float64)
    delta = np.asarray(paired, dtype=np.float64)
    def ci(values):
        mean = float(values.mean())
        half = float(1.96 * values.std(ddof=1) / np.sqrt(n)) if n > 1 else None
        return [mean-half, mean+half] if half is not None else None
    return {"replicates": n, "games_per_replicate": games,
            "p1_win_d1": float((1+d1.mean())/2),
            "p1_win_d1_ci95": ci((1+d1)/2),
            "p1_win_two_step": float((1+two.mean())/2),
            "p1_win_two_step_ci95": ci((1+two)/2),
            "paired_p1_gain_two_minus_d1": float(delta.mean()),
            "paired_gain_ci95": ci(delta),
            "replicate_p1_payoffs_d1": payoffs_d1,
            "replicate_p1_payoffs_two_step": payoffs_two,
            "replicate_paired_gains": paired}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--p22", type=Path, required=True)
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--target", choices=("pure_b", "p22_b", "m02", "m07"), required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--replicates", type=int, default=8)
    ap.add_argument("--games", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=20261022)
    ap.add_argument("--top-raises", type=int, default=2)
    ap.add_argument("--epsilon", type=float, default=0.005)
    ap.add_argument("--min-opening-mass", type=float, default=0.02)
    ap.add_argument("--max-prefetch-histories", type=int, default=6000)
    args = ap.parse_args()
    if min(args.replicates, args.games, args.batch, args.top_raises,
           args.max_prefetch_histories) < 1 or args.epsilon < 0:
        ap.error("Positive sample/search counts and nonnegative epsilon required")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    base, spec = load_policy(str(args.blueprint))
    base.device = torch.device("cuda")
    base.model_p1.to(base.device)
    base.model_p2.to(base.device)
    base.eval()
    baseline_responder = OverlayResponder(base, None, {}, cache_size=20_000)
    baseline = baseline_responder._probs(0)[:, 1:].astype(np.float32)
    n, k = baseline.shape
    targets = load_targets(args.run_root, args.p22, baseline, n, k)
    opening, response_rows = targets[args.target]
    pairs, pair_weights = deal_distribution(spec, baseline_responder.hands)
    hand_weights = np.bincount(pairs[:, 0], weights=pair_weights, minlength=n)
    claim_masses = {name: hand_weights @ policy_opening
                    for name, (policy_opening, _) in targets.items()}
    selected_claims = np.flatnonzero(np.max(np.stack(list(claim_masses.values())),
                                          axis=0) >= args.min_opening_mass)
    coverage = {name: float(masses[selected_claims].sum())
                for name, masses in claim_masses.items()}
    selected = set(int(x) for x in selected_claims)
    d1 = OverlayResponder(base, opening, response_rows, cache_size=80_000)
    d2 = TwoStepOverlay(base, opening, response_rows, args.epsilon)
    engine = BatchedOpeningRollout(str(args.blueprint), "cuda")
    engine.responder = d1
    engine.batch_responder = True
    engine.responder_history_batch_size = 32
    choices_path = args.output / "two_step_first_choices.npy"
    choices = (np.load(choices_path) if choices_path.exists() else
               np.full((k, n), -2, dtype=np.int16))
    if choices.shape != (k, n):
        raise ValueError("Saved two-step choice cache has the wrong shape")
    metrics_path = args.output / "metrics.json"
    old = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None
    config = {"replicates": args.replicates, "games": args.games,
              "batch": args.batch, "seed": args.seed,
              "top_raises": args.top_raises, "epsilon": args.epsilon,
              "min_opening_mass": args.min_opening_mass,
              "max_prefetch_histories": args.max_prefetch_histories}
    if old and any(value != old["config"].get(key)
                   for key, value in config.items() if key != "replicates"):
        raise ValueError("Saved metrics use a different evaluation configuration")
    d1_scores = list(old["summary"]["replicate_p1_payoffs_d1"]) if old else []
    two_scores = list(old["summary"]["replicate_p1_payoffs_two_step"]) if old else []
    paired_scores = list(old["summary"]["replicate_paired_gains"]) if old else []
    if args.replicates < len(d1_scores):
        raise ValueError("Requested fewer replicates than are already saved")
    counters = {"new_root_choices": 0, "changed_root_choices": 0,
                "searched_raises": 0, "largest_prefetch": 0}
    started = time.perf_counter()
    for rep in range(len(d1_scores), args.replicates):
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, rep]))
        d1_sum = two_sum = paired_sum = 0.0
        for first in range(0, args.games, args.batch):
            count = min(args.batch, args.games-first)
            deal = pairs[rng.choice(len(pairs), size=count, p=pair_weights)]
            h0, h1 = deal[:, 0].astype(np.uint8), deal[:, 1].astype(np.uint8)
            c = sample_opening(opening, h0, rng.random(count))
            uniforms = rng.random((count, k), dtype=np.float32)
            baseline_return = engine.run(h0, h1, c, uniforms,
                                         p1_response_rows=response_rows)
            keys = {(int(claim), int(hand)) for claim, hand in zip(c, h1)
                    if int(claim) in selected}
            for claim, hand in sorted(keys):
                if choices[claim, hand] != -2:
                    continue
                action, info = improved_first_choice(
                    d1, d2, claim, hand, args.top_raises,
                    args.max_prefetch_histories)
                choices[claim, hand] = action
                counters["new_root_choices"] += 1
                counters["changed_root_choices"] += int(info["changed"])
                counters["searched_raises"] += info["searched_raises"]
                counters["largest_prefetch"] = max(counters["largest_prefetch"],
                                                    info["largest_prefetch"])
            old_actions = {(claim, hand): int(engine.root_choices[claim, hand])
                           for claim, hand in keys}
            for claim, hand in keys:
                engine.root_choices[claim, hand] = choices[claim, hand]
            two_return = engine.run(h0, h1, c, uniforms,
                                    p1_response_rows=response_rows)
            for (claim, hand), action in old_actions.items():
                engine.root_choices[claim, hand] = action
            d1_sum += float(baseline_return.sum())
            two_sum += float(two_return.sum())
            paired_sum += float(((two_return-baseline_return)/2).sum())
            write_json(args.output / "progress.json", {
                "status": "running", "target": args.target,
                "replicate": rep+1, "completed_games_in_replicate": first+count,
                "games_per_replicate": args.games,
                "elapsed_seconds": time.perf_counter()-started,
                "new_root_choices": counters["new_root_choices"]})
        d1_scores.append(d1_sum / args.games)
        two_scores.append(two_sum / args.games)
        paired_scores.append(paired_sum / args.games)
        save_choice_cache(choices_path, choices)
        write_json(metrics_path, {"target": args.target, "config": config,
                   "selected_opening_claims": selected_claims.tolist(),
                   "selected_claim_coverage": coverage,
                   "choice_counters_this_process": counters,
                   "summary": summarize(d1_scores, two_scores, paired_scores,
                                        args.games)})
    write_json(args.output / "progress.json", {
        "status": "complete", "target": args.target,
        "replicates": args.replicates, "games_per_replicate": args.games,
        "elapsed_seconds": time.perf_counter()-started,
        "new_root_choices": counters["new_root_choices"]})
    print(json.dumps(json.loads(metrics_path.read_text(encoding="utf-8"))), flush=True)


if __name__ == "__main__":
    main()
