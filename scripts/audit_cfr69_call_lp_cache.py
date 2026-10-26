"""Inspect saved receding Call-horizon rows for policy legality."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cache", type=Path)
    args = ap.parse_args()
    bad = []
    with np.load(args.cache) as data:
        for name in data.files:
            hid = int(name[1:])
            history = [c for c in range(69) if (hid >> c) & 1]
            row = data[name]
            illegal = float(np.max(row[:, 1:history[-1] + 2], initial=0.))
            minimum = float(np.min(row))
            error = float(np.max(np.abs(row.sum(axis=1) - 1.)))
            if illegal > 1e-7 or minimum < -1e-7 or error > 1e-5:
                bad.append({"history": history, "illegal_max": illegal,
                            "min": minimum, "row_sum_error": error})
    print(json.dumps({"rows": len(data.files), "bad": bad}, indent=2))


if __name__ == "__main__":
    main()
