"""Compare isolated chunked P2-forward pilots to the selected Q path."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def main() -> None:
    base = Path("artifacts/cfr69_q_current_band_20261023/selected/values.npy")
    root = Path("artifacts/cfr69_q_chunked_workers_20261023")
    reference = np.load(base).astype(np.float32)
    for directory in sorted(root.glob("w*")):
        if not (directory / "metrics.json").exists():
            continue
        actual = np.load(directory / "values.npy").astype(np.float32)
        difference = np.abs(actual - reference)
        changed = np.argwhere(difference > 0)
        print(json.dumps({
            "workers": directory.name,
            "seconds": json.loads((directory / "metrics.json").read_text())[
                "seconds_wall_parallel"],
            "changed_entries": int(len(changed)),
            "max_abs_difference": float(difference.max()),
            "mean_abs_difference": float(difference.mean()),
            "changed_roots": int(np.count_nonzero(np.any(difference > 0, axis=1))),
        }))


if __name__ == "__main__":
    main()
