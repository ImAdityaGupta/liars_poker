"""Measure terminal claims and late blueprint decisions against a saved policy.

At a stochastic blueprint decision, CALL probability is banked exactly and a
continuing claim is sampled conditionally. Each trajectory therefore returns a
probability distribution over its possible terminal claims. The resulting
estimates are unbiased for actual play and have less CALL-sampling noise.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor  # noqa: E402
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse  # noqa: E402
from liars_poker.core import possible_starting_hands  # noqa: E402
from liars_poker.infoset import CALL  # noqa: E402
from liars_poker.serialization import load_policy  # noqa: E402

SCENARIOS = ("blueprint_self", "responder_first", "responder_second")


def deal_table(spec):
    hands = tuple(possible_starting_hands(spec))
    weights = np.asarray([
        [adjustment_factor(spec, (), first) * adjustment_factor(spec, first, second)
         for second in hands]
        for first in hands
    ], dtype=np.float64)
    pairs = np.argwhere(weights > 0)
    probabilities = weights[pairs[:, 0], pairs[:, 1]]
    probabilities /= probabilities.sum()
    return pairs, probabilities


def play_banked(solver, hands, scenario: str, rng, cutoff: int):
    """Return terminal-claim mass and first eligible blueprint decisions."""
    k = solver.k
    ended = np.zeros(k, dtype=np.float64)
    eligible = np.zeros((2, k), dtype=np.float64)
    seen_eligible = [False, False]
    blueprint_seats = ({0, 1} if scenario == "blueprint_self" else
                       {1} if scenario == "responder_first" else {0})
    history = 0
    mass = 1.0
    for _ in range(k + 1):
        actor = history.bit_count() & 1
        last = history.bit_length() - 1
        if last >= cutoff and actor in blueprint_seats and not seen_eligible[actor]:
            eligible[actor, last] += mass
            seen_eligible[actor] = True
        if actor not in blueprint_seats:
            action = solver._choice(history, int(hands[actor]), actor)
            if action == CALL:
                ended[last] += mass
                break
        else:
            row = solver._probs(history)[int(hands[actor])]
            actions = solver._actions(history)
            call_probability = float(row[0]) if CALL in actions else 0.0
            if not 0 <= call_probability <= 1 + 1e-6:
                raise ValueError("Invalid CALL probability")
            if last >= 0:
                ended[last] += mass * call_probability
            mass *= max(0.0, 1.0 - call_probability)
            if mass == 0:
                break
            claims = [action for action in actions if action != CALL]
            if not claims:
                raise ValueError("Positive continuing mass with no legal claim")
            probabilities = np.asarray([row[action + 1] for action in claims], dtype=np.float64)
            total = float(probabilities.sum())
            if total <= 0 or abs(total - (1 - call_probability)) > 1e-4:
                raise ValueError("Policy action probabilities do not sum to one")
            threshold = float(rng.random()) * total
            index = int(np.searchsorted(np.cumsum(probabilities), threshold, side="right"))
            action = claims[min(index, len(claims) - 1)]
        history |= 1 << action
    else:
        raise RuntimeError("Play exceeded the maximum number of claims")
    if not np.isclose(ended.sum(), 1.0, atol=1e-5):
        raise ValueError(f"Terminal claim mass is {ended.sum()}, expected one")
    return ended, eligible


class Moments:
    def __init__(self, shape):
        self.total = np.zeros(shape, dtype=np.float64)
        self.square = np.zeros(shape, dtype=np.float64)

    def add(self, value):
        self.total += value
        self.square += value * value

    def report(self, n):
        mean = self.total / n
        variance = np.maximum(0.0, (self.square - n * mean * mean) / max(1, n - 1))
        return {"mean": mean.tolist(), "se": np.sqrt(variance / n).tolist()}


def run(args):
    torch.set_num_threads(args.threads)
    policy, spec = load_policy(str(args.policy))
    if len(policy.encoder.rules.claims) != 69:
        raise ValueError("Expected a 69-claim policy")
    policy.device = torch.device(args.device)
    for model in (policy.model_p1, policy.model_p2):
        model.to(policy.device)
    policy.eval()
    solver = BatchedLimitedBestResponse(policy, depth=1, cache_size=5000,
                                        max_batch_histories=128)
    pairs, pair_probability = deal_table(spec)
    fingerprint = hashlib.sha256()
    for name in ("metadata.json", "blobs.npz"):
        fingerprint.update((args.policy / name).read_bytes())
    output = {"policy": str(args.policy), "policy_sha256": fingerprint.hexdigest(),
              "seed": args.seed, "games_per_scenario": args.games,
              "cutoff": args.cutoff, "device": args.device, "scenarios": {}}
    for scenario_index, scenario in enumerate(SCENARIOS):
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, scenario_index]))
        sampled_pairs = rng.choice(len(pairs), size=args.games, p=pair_probability)
        end_moments = Moments((solver.k,))
        reach_moments = Moments((solver.k,))
        eligible_moments = Moments((2, solver.k))
        any_eligible_moments = Moments((2,))
        start = time.perf_counter()
        for index, pair_index in enumerate(sampled_pairs, 1):
            ended, eligible = play_banked(solver, pairs[pair_index], scenario, rng, args.cutoff)
            end_moments.add(ended)
            reach_moments.add(np.cumsum(ended[::-1])[::-1])
            eligible_moments.add(eligible)
            any_eligible_moments.add(eligible.sum(axis=1))
            if index % args.cache_reset_games == 0:
                solver._reach.cache_clear()
                solver._plan.cache_clear()
                solver._choice.cache_clear()
            if index % args.progress_games == 0:
                print(json.dumps({"scenario": scenario, "completed": index,
                                  "elapsed_s": round(time.perf_counter() - start, 1),
                                  "reach_60": reach_moments.total[60] / index,
                                  "eligible_60": (any_eligible_moments.total / index).tolist()}),
                      flush=True)
        output["scenarios"][scenario] = {
            "seconds": time.perf_counter() - start,
            "terminal_claim": end_moments.report(args.games),
            "reach_claim_or_higher": reach_moments.report(args.games),
            "first_blueprint_decision_at_or_above_cutoff": eligible_moments.report(args.games),
            "any_blueprint_decision_at_or_above_cutoff": any_eligible_moments.report(args.games),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "policy_sha256": output["policy_sha256"]}),
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--games", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=604069)
    parser.add_argument("--cutoff", type=int, default=60)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--progress-games", type=int, default=1000)
    parser.add_argument("--cache-reset-games", type=int, default=1000)
    args = parser.parse_args()
    if args.games < 1 or not 0 <= args.cutoff < 69:
        parser.error("--games must be positive and --cutoff must be 0..68")
    run(args)


if __name__ == "__main__":
    main()
