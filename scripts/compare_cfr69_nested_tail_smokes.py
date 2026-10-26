"""Compare two saved nested-tail root strategies under common hand reach."""
from __future__ import annotations

import argparse
import json

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("baseline")
    ap.add_argument("candidate")
    args = ap.parse_args()
    baseline = np.load(args.baseline + ".rows.npy")
    candidate = np.load(args.candidate + ".rows.npy")
    chance = np.load(args.baseline + ".chance.npy")
    if baseline.shape != candidate.shape or baseline.shape[0] != chance.shape[0]:
        raise ValueError("Incompatible saved strategy or hand-reach shapes")
    hand_weight = chance.sum(axis=1)
    tv = .5 * np.abs(candidate - baseline).sum(axis=1)
    print(json.dumps({"baseline": args.baseline, "candidate": args.candidate,
                      "weighted_policy_tv": float(np.dot(hand_weight, tv)),
                      "max_hand_tv": float(tv.max())}, indent=2))


if __name__ == "__main__":
    main()
