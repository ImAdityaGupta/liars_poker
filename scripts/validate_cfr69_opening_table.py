"""Check a batched opening-value table against its raw samples and deal mask."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    args = parser.parse_args()
    root = args.table
    status = json.loads((root / "status.json").read_text(encoding="utf-8"))
    pairs = np.load(root / "pairs.npy")
    chance = np.load(root / "chance.npy")
    raw = np.load(root / "raw_values.npy", mmap_mode="r")
    values = np.load(root / "values.npy", mmap_mode="r")
    exact_call = np.load(root / "always_call_exact.npy", mmap_mode="r")
    claims = status["opening_stop"] - status["opening_start"]
    if status["status"] != "complete":
        raise ValueError("Table is incomplete")
    if raw.shape != (claims, status["reps"], len(pairs)):
        raise ValueError("Raw array shape differs from manifest")
    if values.shape != (claims, 126, 126) or exact_call.shape != values.shape:
        raise ValueError("Dense table shape differs from expected game")
    legal = chance > 0
    if len(pairs) != int(legal.sum()) or not np.isclose(chance.sum(), 1.0):
        raise ValueError("Deal distribution is invalid")
    if (not np.isfinite(raw).all() or not np.isfinite(values[:, legal]).all()
            or not np.isnan(values[:, ~legal]).all()):
        raise ValueError("Payoff table has missing or illegal entries")
    if not np.array_equal(exact_call[:, legal] ** 2, np.ones_like(exact_call[:, legal])):
        raise ValueError("Exact CALL payoff is not +1 or -1")
    difference = np.abs(values[:, pairs[:, 0], pairs[:, 1]] - raw.mean(axis=1))
    max_error = float(difference.max())
    if max_error > 1e-6:
        raise ValueError(f"Table means differ from raw samples: {max_error}")
    print(json.dumps({"status": "valid", "legal_pairs": len(pairs),
                      "openings": claims, "reps": status["reps"],
                      "rollouts": status["rollouts"],
                      "max_raw_mean_error": max_error}))


if __name__ == "__main__":
    main()
