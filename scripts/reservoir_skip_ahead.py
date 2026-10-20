"""Experimental Algorithm-R skip-ahead sampler used by traversal profiling."""
from __future__ import annotations

import random

import numpy as np

from liars_poker.algo.reservoir_skip_ahead import skip_ahead_source_rows


def check_uniform_inclusion(repetitions: int = 10_000) -> dict[str, float | int]:
    capacity, incoming = 4, 16
    counts = np.zeros(capacity + incoming, dtype=np.int64)
    for seed in range(repetitions):
        values = np.arange(capacity, dtype=np.int64)
        slots, sources = skip_ahead_source_rows(
            capacity, capacity, incoming, random.Random(seed)
        )
        values[slots] = capacity + sources
        counts[values] += 1
    expected = repetitions * capacity / (capacity + incoming)
    return {
        "repetitions": repetitions,
        "expected_count_per_record": expected,
        "min_count": int(counts.min()),
        "max_count": int(counts.max()),
        "chi_square_df19": float(np.square(counts - expected).sum() / expected),
        "max_relative_deviation": float(np.max(np.abs(counts - expected)) / expected),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(check_uniform_inclusion(), indent=2))
