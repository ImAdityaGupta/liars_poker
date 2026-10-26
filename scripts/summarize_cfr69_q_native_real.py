"""Compare the isolated native P1 responder scorer against the float64 path."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def summary(directory: Path) -> dict:
    metrics = json.loads((directory / "metrics.json").read_text())
    workers = [json.loads(path.read_text()) for path in directory.glob("worker_*.json")]
    return {
        "seconds": metrics["seconds_wall_parallel"],
        "score_seconds": sum(w.get("responder_choice_score_seconds", 0) for w in workers),
        "network_seconds": sum(w.get("responder_network_seconds", 0) for w in workers),
        "native_fallback_hands": sum(w.get("native_fallback_hands", 0) for w in workers),
    }


def main() -> None:
    root = Path("artifacts/cfr69_q_native_real_20261023")
    old = Path("artifacts/cfr69_q_current_band_20261023/selected")
    for name, reference, candidate in (
        ("single", root / "selected_198", root / "native_198"),
        ("frontier", old, root / "native_frontier"),
        ("current", root / "selected_current", root / "native_current"),
    ):
        if not (candidate / "metrics.json").exists():
            print(json.dumps({"case": name, "status": "pending"}))
            continue
        left = np.load(reference / "values.npy")
        right = np.load(candidate / "values.npy")
        if name == "frontier":
            # Earlier selected benchmark covers exactly the same 64 root indices.
            assert left.shape == right.shape, (left.shape, right.shape)
        diff = np.abs(left.astype(np.float64) - right.astype(np.float64))
        base = summary(reference)
        new = summary(candidate)
        print(json.dumps({"case": name, "shape": list(left.shape),
                          "changed_entries": int(np.count_nonzero(left != right)),
                          "max_abs_difference": float(diff.max()),
                          "baseline": base, "native": new,
                          "speedup": base["seconds"] / new["seconds"]}))


if __name__ == "__main__":
    main()
