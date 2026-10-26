"""Check live Q02 saved values against the validated current-frontier pilot."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def main() -> None:
    root = Path("artifacts/cfr69_p2_nested_meta_20261023/leaf_table_p1_d1_q01")
    selected = Path("artifacts/cfr69_q_current_band_20261023/selected")
    progress = json.loads((root / "progress.json").read_text())
    workers = [json.loads((root / f"worker_{wid}.json").read_text())
               for wid in range(8)]
    pending = [index for index in range(12950, 13014)
               if workers[index % 8]["completed_items"] <= index // 8]
    if pending:
        print(json.dumps({"status": "pending", "pending_indices": pending,
                          "worker_completed_items": [
                              w["completed_items"] for w in workers]}))
        return
    actual = np.load(root / "values.npy", mmap_mode="r")[12950:13014]
    expected = np.load(selected / "values.npy", mmap_mode="r")
    difference = np.abs(actual.astype(np.float32) - expected.astype(np.float32))
    print(json.dumps({
        "completed_histories": progress["completed_histories"],
        "compared_roots": len(expected),
        "compared_values": int(expected.size),
        "changed_entries": int(np.count_nonzero(difference)),
        "max_abs_difference": float(difference.max()),
    }))


if __name__ == "__main__":
    main()
