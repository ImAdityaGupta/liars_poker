"""Combine disjoint constrained-LP root summaries and verify 100-root coverage."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    files = [args.run / "summary.json", *sorted(args.run.glob("summary_*.json"))]
    rows = []
    for path in files:
        if path.exists():
            rows.extend(json.loads(path.read_text(encoding="utf-8"))["roots"])
    keys = [tuple(row["root"]) for row in rows]
    if len(keys) != 100 or len(set(keys)) != 100:
        raise ValueError(f"Expected 100 distinct roots, got {len(keys)} rows and {len(set(keys))} unique")
    improvement = np.asarray([
        row["weighted_entered_p1_candidate"] - row["weighted_entered_p1_previous"]
        for row in rows])
    result = {
        "root_count": len(rows),
        "predicted_entered_p1_gain_mean_unweighted": float(improvement.mean()),
        "predicted_entered_p1_gain_min": float(improvement.min()),
        "predicted_entered_p1_gain_median": float(np.median(improvement)),
        "predicted_entered_p1_gain_max": float(improvement.max()),
        "roots_with_positive_predicted_gain": int(np.count_nonzero(improvement > 0)),
        "mean_tv_candidate_vs_P04_unweighted": float(np.mean([
            row["mean_tv_candidate_vs_previous"] for row in rows])),
        "max_in_sample_p2_guard_gain": float(max(
            row["candidate_guard_max_p2_gain"] for row in rows)),
        "in_sample_guard_violations_gt_1e_5": int(sum(
            row["candidate_guard_violations_gt_1e_5"] for row in rows)),
        "sum_root_lp_seconds": float(sum(row["lp_seconds"] for row in rows)),
        "rows": sorted(rows, key=lambda row: tuple(row["root"])),
    }
    target = args.run / "aggregate_summary.json"
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "rows"}),
          flush=True)


if __name__ == "__main__":
    main()
