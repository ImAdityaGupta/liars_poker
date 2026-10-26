"""Check that two Q responder fetch paths produce the same leaf values."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("vectorized", type=Path)
    args = parser.parse_args()
    a = np.load(args.original / "values.npy").astype(np.float32)
    b = np.load(args.vectorized / "values.npy").astype(np.float32)
    if a.shape != b.shape:
        raise ValueError(f"Different shapes: {a.shape} versus {b.shape}")
    difference = np.abs(a - b)
    print({"shape": a.shape, "changed_entries": int(np.count_nonzero(difference)),
           "maximum_absolute_difference": float(difference.max()),
           "mean_absolute_difference": float(difference.mean())})


if __name__ == "__main__":
    main()
