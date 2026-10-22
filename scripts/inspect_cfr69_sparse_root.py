"""Summarize how one solved third-decision response differs from B."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.serialization import load_policy
from scripts.cfr69_nested_handoff import P1PrefixPolicy, counterfactual_pair_weights


def run(blueprint: Path, snapshot: Path, artifact: Path) -> dict:
    summary = json.loads((artifact / "summary.json").read_text(encoding="utf-8"))
    root = tuple(summary["root"])
    policy, spec = load_policy(str(blueprint))
    br = BatchedLimitedBestResponse(policy, depth=1)
    prefix = P1PrefixPolicy.from_files(snapshot / "opening.npy", snapshot)
    chance, counterfactual_mass = counterfactual_pair_weights(
        spec, br.hands, prefix, root)
    weights = chance.sum(axis=1)
    columns = [0, *[a + 1 for a in summary["actions"][1:]]]
    baseline = br._probs(sum(1 << c for c in root))[:, columns]
    response = np.load(artifact / "response.npy")
    if response.shape != baseline.shape:
        raise ValueError("Response and B action shapes disagree")
    tv = .5 * np.abs(response-baseline).sum(axis=1)
    output = {"root": list(root), "counterfactual_mass": counterfactual_mass,
              "mean_hand_tv": float(np.dot(weights, tv)),
              "max_hand_tv": float(tv.max()),
              "supported_hands": int((weights > 0).sum()),
              "hands_tv_over_0_01": int(((tv > .01) & (weights > 0)).sum()),
              "b_call": float(np.dot(weights, baseline[:, 0])),
              "new_call": float(np.dot(weights, response[:, 0])),
              "saved_response_candidate": summary.get("saved_response_candidate")}
    print(json.dumps(output, indent=2), flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    args = parser.parse_args()
    run(args.blueprint, args.snapshot, args.artifact)


if __name__ == "__main__":
    main()
