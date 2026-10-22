"""Audit opening sampling for out-of-range claims in fresh responder games."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.serialization import load_policy
from scripts.benchmark_cfr69_opening_rollouts import deal_distribution
from liars_poker.core import possible_starting_hands


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--opening", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=64)
    parser.add_argument("--games", type=int, default=8192)
    args = parser.parse_args()
    policy, spec = load_policy(str(args.blueprint))
    hands = possible_starting_hands(spec)
    pairs, pair_probability = deal_distribution(spec, hands)
    opening = np.load(args.opening).astype(np.float32)
    if opening.shape != (len(hands), len(policy.rules.claims)):
        raise ValueError("Unexpected opening shape")
    failures = []
    for rep in range(args.replicates):
        rng = np.random.default_rng(np.random.SeedSequence([20261020, 991, rep]))
        selected_pairs = rng.choice(len(pairs), size=args.games, p=pair_probability)
        h0 = pairs[selected_pairs, 0]
        draw = rng.random(args.games)
        chosen = (np.cumsum(opening[h0], axis=1) <= draw[:, None]).sum(axis=1)
        bad = np.flatnonzero(chosen >= opening.shape[1])
        for index in bad:
            failures.append({"replicate": rep + 1, "game_index": int(index),
                             "hand_index": int(h0[index]),
                             "draw": float(draw[index]),
                             "cumulative_last": float(np.cumsum(opening[h0[index]])[-1])})
    sums = opening.sum(axis=1)
    print(json.dumps({"bad_openings": failures,
                      "min_row_sum": float(sums.min()),
                      "max_row_sum": float(sums.max())}, indent=2))


if __name__ == "__main__":
    main()
