"""Summarize changes between two saved Q first-reply policy tables."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--q01", type=Path, required=True)
    ap.add_argument("--q02", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    a = np.load(args.q01).astype(np.float64)
    b = np.load(args.q02).astype(np.float64)
    if a.shape != b.shape or a.shape != (69, 126, 70):
        raise ValueError(f"Unexpected first-reply table shapes: {a.shape}, {b.shape}")
    if not (np.allclose(a.sum(-1), 1, atol=1e-5) and
            np.allclose(b.sum(-1), 1, atol=1e-5)):
        raise ValueError("One of the reply tables is not normalized")

    tv = np.abs(a-b).sum(-1) / 2
    by_claim = []
    for c in range(69):
        by_claim.append({
            "opening_claim": c,
            "mean_tv": float(tv[c].mean()),
            "median_tv": float(np.median(tv[c])),
            "rows_tv_above_0_1": int(np.count_nonzero(tv[c] > 0.1)),
            "q01_mean_call": float(a[c, :, 0].mean()),
            "q02_mean_call": float(b[c, :, 0].mean()),
            "q01_mean_raise_claim": float((a[c, :, 1:] *
                                           np.arange(69)[None, :]).sum(-1).mean()),
            "q02_mean_raise_claim": float((b[c, :, 1:] *
                                           np.arange(69)[None, :]).sum(-1).mean()),
        })
    result = {
        "mean_tv_all_rows": float(tv.mean()),
        "median_tv_all_rows": float(np.median(tv)),
        "rows_tv_above_0_1": int(np.count_nonzero(tv > 0.1)),
        "total_rows": int(tv.size),
        "mean_tv_claims_8_to_11": float(tv[8:12].mean()),
        "by_opening_claim": by_claim,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items()
                      if key != "by_opening_claim"}))
    for item in sorted(by_claim, key=lambda d: d["mean_tv"], reverse=True)[:12]:
        print(json.dumps(item))


if __name__ == "__main__":
    main()
