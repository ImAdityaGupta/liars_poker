"""Compare saved old/new R0 value columns at completed roots."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('old', type=Path)
    parser.add_argument('new', type=Path)
    args = parser.parse_args()
    for root in sorted((args.new / 'roots').glob('c*_r*')):
        old = args.old / 'roots' / root.name / 'column_R0.npy'
        new = root / 'column_R0.npy'
        if not old.exists() or not new.exists():
            continue
        a = np.load(old)
        b = np.load(new)
        delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
        print(json.dumps({
            'root': root.name,
            'shape': list(a.shape),
            'equal': bool(np.array_equal(a, b)),
            'mean_abs': float(delta.mean()),
            'max_abs': float(delta.max()),
            'fraction_over_1e-4': float(np.mean(delta > 1e-4)),
            'old_mean': float(a.mean()),
            'new_mean': float(b.mean()),
        }))


if __name__ == '__main__':
    main()
