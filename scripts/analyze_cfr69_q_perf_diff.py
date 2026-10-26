"""Summarize paired eight-root Q performance benchmark value differences."""
from __future__ import annotations

from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np


def main() -> None:
    root = Path("artifacts/cfr69_q_production_perf_local_20261023")
    original = np.load(root / "original_values.npy").astype(np.float32)
    vectorized = np.load(root / "vectorized_values.npy").astype(np.float32)
    pairs = np.load(root / "hand_pairs.npy")
    triples = list(combinations(range(69), 3))
    delta = np.abs(original - vectorized)
    changed = np.argwhere(delta > 0)
    print("shape", original.shape, "changed", len(changed))
    print("by_root", dict(sorted(Counter(int(r) for r, _ in changed).items())))
    for r, h in sorted(changed, key=lambda item: -delta[tuple(item)]):
        print({"public_index": 198 + int(r), "claims": triples[198 + int(r)],
               "pair_index": int(h), "hands": pairs[h].tolist(),
               "original": float(original[r, h]),
               "vectorized": float(vectorized[r, h]),
               "abs_difference": float(delta[r, h])})


if __name__ == "__main__":
    main()
