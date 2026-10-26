"""Summarize paired, isolated Q continuation variants at the current frontier."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def main() -> None:
    root = Path("artifacts/cfr69_q_current_band_20261023")
    reference = np.load(root / "baseline" / "values.npy")
    for tag in ("baseline", "selected", "first_p2", "shared_p2"):
        directory = root / tag
        if not (directory / "metrics.json").exists():
            continue
        values = np.load(directory / "values.npy")
        changed = values != reference
        diff = np.abs(values.astype(np.float32) - reference.astype(np.float32))
        workers = [json.loads(path.read_text()) for path in
                   sorted(directory.glob("worker_*.json"))]
        print(json.dumps({
            "variant": tag,
            "seconds": json.loads((directory / "metrics.json").read_text())[
                "seconds_wall_parallel"],
            "changed_entries": int(changed.sum()),
            "max_abs_difference": float(diff.max()),
            "mean_abs_difference": float(diff.mean()),
            "p2_shared_queries": sum(w.get("p2_shared_queries", 0) for w in workers),
            "p2_shared_seconds": sum(w.get("p2_shared_seconds", 0) for w in workers),
            "p2_shared_rows": sum(w.get("p2_shared_rows", 0) for w in workers),
            "p2_shared_unique_histories": sum(
                w.get("p2_shared_unique_histories", 0) for w in workers),
            "max_worker_rss_gb": max(w.get("rss_bytes", 0) for w in workers) / 1e9,
        }))


if __name__ == "__main__":
    main()
