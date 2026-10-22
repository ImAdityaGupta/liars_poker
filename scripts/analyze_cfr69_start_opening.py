"""Compare a sampled start-of-game CFR+ opening with pinned P22."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()
    base = np.load(args.baseline)
    candidate = np.load(args.candidate)
    if base.shape != candidate.shape:
        raise ValueError("Opening tables have different shapes")
    tv = np.abs(candidate - base).sum(axis=1) / 2
    biggest = np.argsort(tv)[-10:][::-1]
    print(json.dumps({
        "shape": list(base.shape),
        "changed_hands": int(np.count_nonzero(tv > 1e-6)),
        "mean_tv": float(tv.mean()),
        "median_tv": float(np.median(tv)),
        "max_tv": float(tv.max()),
        "hand_tv_quantiles": np.quantile(tv, [0, .25, .5, .75, .9, 1]).tolist(),
        "largest_changes": [{"hand_index": int(h), "tv": float(tv[h]),
                             "base_top_claim": int(base[h].argmax()),
                             "candidate_top_claim": int(candidate[h].argmax()),
                             "base_top_probability": float(base[h].max()),
                             "candidate_top_probability": float(candidate[h].max())}
                            for h in biggest],
    }, indent=2))


if __name__ == "__main__":
    main()
