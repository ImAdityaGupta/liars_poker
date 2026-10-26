"""Measure exact P2-hand support after Q01's first public reply."""
from __future__ import annotations

from itertools import combinations
import json
from pathlib import Path

import numpy as np


def main() -> None:
    snapshot = Path("artifacts/cfr69_p2_nested_meta_20261023/solve_q01/snapshot_02000")
    first = np.load(snapshot / "p2_first.npy", mmap_mode="r")
    triples = np.asarray(list(combinations(range(69), 3)), dtype=np.uint8)
    support = np.count_nonzero(first[:, :, 1:] > 0, axis=1)
    counts = support[triples[:, 0], triples[:, 1]]
    weight = first[triples[:, 0], :, triples[:, 1] + 1].sum(axis=1)
    selected = first[triples[:, 0], :, triples[:, 1] + 1]
    descending = np.sort(selected, axis=1)[:, ::-1]
    coverage = np.cumsum(descending, axis=1) / descending.sum(axis=1)[:, None]
    for lo, hi in ((0, 512), (12000, 14000), (14000, 18000),
                   (30000, 40000), (50000, len(triples)), (0, len(triples))):
        c = counts[lo:hi]
        w = weight[lo:hi]
        print(json.dumps({
            "index_range": [lo, hi],
            "roots": len(c),
            "support_min": int(c.min()),
            "support_median": float(np.median(c)),
            "support_p90": float(np.quantile(c, 0.9)),
            "support_max": int(c.max()),
            "fraction_support_le_16": float(np.mean(c <= 16)),
            "fraction_support_le_32": float(np.mean(c <= 32)),
            "fraction_support_le_64": float(np.mean(c <= 64)),
            "zero_range_fraction": float(np.mean(c == 0)),
            "reply_mass_weighted_mean_support": float(np.sum(c * w) / np.sum(w))
                if np.sum(w) else None,
            "median_top_k_mass": {str(k): float(np.median(coverage[lo:hi, k - 1]))
                                  for k in (1, 4, 8, 16, 32, 64)},
            "fraction_top_16_above_99pct": float(np.mean(coverage[lo:hi, 15] > .99)),
        }))
    for index in (198, 12950, 13001, 15020, 20000, 50000):
        c, r, a = map(int, triples[index])
        probability = first[c, :, r + 1]
        print(json.dumps({"index": index, "root": [c, r, a],
                          "support": int(np.count_nonzero(probability > 0)),
                          "probability_min_positive": float(
                              probability[probability > 0].min())
                              if np.any(probability > 0) else None,
                          "probability_max": float(probability.max())}))
        print(json.dumps({"index": index, "top_k_mass": {
            str(k): float(coverage[index, k - 1])
            for k in (1, 4, 8, 16, 32, 64)}}))


if __name__ == "__main__":
    main()
