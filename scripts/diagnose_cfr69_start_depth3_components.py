"""Paired fixed-opponent scores for opening and response overlays separately."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.serialization import load_policy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--j-policy", type=Path, required=True)
    parser.add_argument("--p22-opening", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--games", type=int, default=32768)
    args = parser.parse_args()
    policy, spec = load_policy(str(args.blueprint))
    hands = BatchedLimitedBestResponse(policy, depth=1).hands
    pairs, weights = deal_distribution(spec, hands)
    base_opening = np.load(args.p22_opening)
    candidate_opening = np.load(args.candidate / "opening.npy")
    hids = [int(value) for value in json.loads(
        (args.candidate / "response_hids.json").read_text())]
    values = np.load(args.candidate / "response_rows.npy")
    response_rows = dict(zip(hids, values))
    manifest = json.loads((args.candidate / "manifest.json").read_text())
    visits = np.asarray(manifest["opening_hand_visits"])
    restricted_opening = candidate_opening.copy()
    restricted_opening[visits < 20] = base_opening[visits < 20]
    rng = np.random.default_rng(20261022)
    result = {}
    for name, opponent in (("B", None), ("J", args.j_policy)):
        engine = BatchedOpeningRollout(str(args.blueprint), "cuda",
                                       opponent=str(opponent) if opponent else None)
        scores = {key: 0.0 for key in ("baseline", "opening_only",
                                        "response_only", "both", "opening_20")}
        for at in range(0, args.games, 8192):
            count = min(8192, args.games - at)
            drawn = pairs[rng.choice(len(pairs), size=count, p=weights)]
            h0 = drawn[:, 0].astype(np.uint8)
            h1 = drawn[:, 1].astype(np.uint8)
            choice = rng.random(count)
            uniforms = rng.random((count, engine.n_claims), dtype=np.float32)
            claims = {}
            for label, table in (("base", base_opening), ("candidate", candidate_opening),
                                 ("restricted", restricted_opening)):
                claims[label] = (np.cumsum(table[h0], axis=1)
                                 <= choice[:, None]).sum(axis=1).clip(0, engine.n_claims - 1)
            settings = (("baseline", "base", None),
                        ("opening_only", "candidate", None),
                        ("response_only", "base", response_rows),
                        ("both", "candidate", response_rows),
                        ("opening_20", "restricted", None))
            for label, choice_label, rows in settings:
                scores[label] += float(engine.run(h0, h1,
                                                 claims[choice_label].astype(np.uint8),
                                                 uniforms, p1_response_rows=rows).sum())
        result[name] = {key: (value / args.games + 1) / 2
                        for key, value in scores.items()}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
