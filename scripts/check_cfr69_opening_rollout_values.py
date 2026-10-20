"""Compare two saved opening-leaf value arrays."""
from __future__ import annotations

import argparse
import json

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first")
    parser.add_argument("second")
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--first-opening", type=int)
    parser.add_argument("--second-opening", type=int)
    parser.add_argument("--opening-count", type=int)
    args = parser.parse_args()
    first = np.load(args.first)
    second = np.load(args.second)
    if args.first_opening is not None:
        first = first[args.first_opening]
    if args.second_opening is not None:
        second = second[args.second_opening]
    if args.opening_count is not None:
        first = first[:args.opening_count]
        second = second[:args.opening_count]
    if first.shape != second.shape:
        raise ValueError(f"Shape mismatch: {first.shape} versus {second.shape}")
    delta = np.abs(first.astype(np.float64) - second.astype(np.float64))
    result = {
        "count": int(delta.size),
        "max_abs": float(delta.max()),
        "mean_abs": float(delta.mean()),
        "over_tolerance": int(np.count_nonzero(delta > args.tolerance)),
        "over_0.01": int(np.count_nonzero(delta > 0.01)),
        "worst_index": int(delta.argmax()),
        "first_at_worst": float(first.flat[delta.argmax()]),
        "second_at_worst": float(second.flat[delta.argmax()]),
    }
    print(json.dumps(result))


if __name__ == "__main__":
    main()
