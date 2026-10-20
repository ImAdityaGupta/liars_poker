from __future__ import annotations

import math
import random

import numpy as np


def skip_ahead_source_rows(
    seen: int, capacity: int, count: int, rng: random.Random
) -> tuple[np.ndarray, np.ndarray]:
    if capacity <= 0 or seen < capacity or count < 0:
        raise ValueError("Expected a full, positive-capacity reservoir and nonnegative count")
    slots = []
    sources = []
    consumed = 0
    while consumed < count:
        current_seen = seen + consumed
        proposal_probability = capacity / (current_seen + 1)
        gap = math.floor(
            math.log1p(-rng.random()) / math.log1p(-proposal_probability)
        ) + 1
        if gap > count - consumed:
            break
        consumed += gap
        actual_probability = capacity / (seen + consumed)
        if rng.random() < actual_probability / proposal_probability:
            slots.append(rng.randrange(capacity))
            sources.append(consumed - 1)
    return np.asarray(slots, dtype=np.int64), np.asarray(sources, dtype=np.int64)
