#!/usr/bin/env python3
"""Compare matched depth-two evaluator shards for the 30-claim Q fork."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def paired_difference(root: Path, left: str, right: str, shards: int) -> dict:
    seat_differences = ([], [])
    for shard in range(shards):
        left_path = root / "shards" / left / f"{shard:03d}.npz"
        right_path = root / "shards" / right / f"{shard:03d}.npz"
        if not left_path.exists() or not right_path.exists():
            continue
        with np.load(left_path, allow_pickle=False) as left_rows, np.load(
            right_path, allow_pickle=False
        ) as right_rows:
            for seat in range(2):
                field = f"seat{seat}"
                seat_differences[seat].append(
                    left_rows[field].astype(np.float64)
                    - right_rows[field].astype(np.float64)
                )
    if not seat_differences[0]:
        raise ValueError("No paired shards found")
    scores = [np.concatenate(rows) for rows in seat_differences]
    difference = sum(float(row.mean()) for row in scores)
    standard_error = math.hypot(*(
        float(row.std(ddof=1) / math.sqrt(len(row))) for row in scores
    ))
    return {
        "left": left,
        "right": right,
        "paired_shards": len(seat_differences[0]),
        "paired_sweeps_per_seat": len(scores[0]),
        "difference_left_minus_right": difference,
        "standard_error": standard_error,
        "ci95": [difference - 1.96 * standard_error,
                 difference + 1.96 * standard_error],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation_root", type=Path)
    parser.add_argument("--minute", type=int, default=60)
    parser.add_argument("--shards", type=int, default=90)
    args = parser.parse_args()
    snapshot = f"{args.minute:04d}m_average_policy"
    print(json.dumps(paired_difference(
        args.evaluation_root / "precise_evaluations",
        f"cq_{snapshot}", f"c0_{snapshot}", args.shards,
    ), indent=2))


if __name__ == "__main__":
    main()
