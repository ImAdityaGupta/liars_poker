"""Summarize corrected paired depth-one scores for P04 and LP mixes."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


ARTIFACTS = Path("artifacts")
RUNS = {
    "P04": "cfr69_corrected_d1_p04_20261021",
    "25% LP": "cfr69_corrected_d1_mix25_20261021",
    "50% LP": "cfr69_corrected_d1_mix50_20261021",
    "Full LP": "cfr69_corrected_d1_guarded100_20261021",
}


def main() -> None:
    scores = {}
    for label, run in RUNS.items():
        path = ARTIFACTS / run / "score.json"
        if not path.exists():
            print(f"{label}: pending ({path})")
            continue
        score = json.loads(path.read_text(encoding="utf-8"))
        p1 = 1 - score["p2_win_probability"]
        lo, hi = score["p2_win_ci95"]
        print(f"{label}: P1 {100*p1:.4f}% [{100*(1-hi):.4f}, "
              f"{100*(1-lo):.4f}]%; {score['replicates']} replicates")
        scores[label] = np.asarray(score["replicate_p1_payoffs"], dtype=np.float64)
    if "P04" not in scores:
        return
    for label, values in scores.items():
        if label == "P04":
            continue
        diffs = (values - scores["P04"]) / 2
        mean = diffs.mean()
        margin = 1.96 * diffs.std(ddof=1) / np.sqrt(len(diffs))
        print(f"{label} minus P04: {100*mean:+.4f} pp "
              f"[{100*(mean-margin):+.4f}, {100*(mean+margin):+.4f}]")


if __name__ == "__main__":
    main()
