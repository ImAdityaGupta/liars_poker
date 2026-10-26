"""Compare paired Q continuation optimization pilots against saved baseline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def roots(path: Path) -> dict[int, float]:
    if not path.exists():
        path = path.parent.parent / f"{path.parent.name}.log"
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        out[int(row["public_index"])] = float(row["root_seconds"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--variants", type=Path, required=True)
    args = ap.parse_args()
    reference = np.load(args.baseline / "values.npy").astype(np.float32)
    config = json.loads((args.baseline / "config.json").read_text())
    pairs = np.load(Path(config["base_table"]) / "hand_pairs.npy")
    baseline_seconds = roots(args.baseline / "worker_0.log")
    print(json.dumps({"tag": "baseline", "root_seconds": baseline_seconds}))
    for directory in sorted(args.variants.iterdir()):
        if not directory.is_dir() or not (directory / "values.npy").exists():
            continue
        actual = np.load(directory / "values.npy").astype(np.float32)
        difference = np.abs(actual - reference)
        changed = np.argwhere(difference > 0)
        print(json.dumps({
            "tag": directory.name,
            "root_seconds": roots(directory / "worker_0.log"),
            "changed_entries": int(np.count_nonzero(difference)),
            "max_abs": float(difference.max()),
            "mean_abs": float(difference.mean()),
            "changed_by_root": np.count_nonzero(difference, axis=1).tolist(),
            "changed_detail": [
                {"root_row": int(row), "hands": pairs[col].tolist(),
                 "baseline": float(reference[row, col]),
                 "variant": float(actual[row, col])}
                for row, col in changed[:8]],
        }))


if __name__ == "__main__":
    main()
