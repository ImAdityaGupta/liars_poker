"""Summarize corrected P1 scores and paired differences from P22+B."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


SCORES = {
    "P22+B": Path("artifacts/cfr69_guarded_rescore_20261020_1550/score_P00.json"),
    "P01": Path("artifacts/cfr69_corrected_d1_p01_20261021/score.json"),
    "P02": Path("artifacts/cfr69_corrected_d1_p02_20261021/score.json"),
    "P03": Path("artifacts/cfr69_corrected_d1_p03_20261021/score.json"),
    "P04": Path("artifacts/cfr69_corrected_d1_p04_20261021/score.json"),
    "25% LP": Path("artifacts/cfr69_corrected_d1_mix25_20261021/score.json"),
    "50% LP": Path("artifacts/cfr69_corrected_d1_mix50_20261021/score.json"),
    "Full LP": Path("artifacts/cfr69_corrected_d1_guarded100_20261021/score.json"),
    "200-root LP": Path("artifacts/cfr69_corrected_d1_guarded200_20261021/score.json"),
    "200-root B/J": Path("artifacts/cfr69_corrected_d1_range_mix_20261021/score.json"),
    "Unguarded eight-option LP": Path("artifacts/cfr69_corrected_d1_unguarded100_20261021/score.json"),
}


def main() -> None:
    by_name = {name: json.loads(path.read_text(encoding="utf-8"))
               for name, path in SCORES.items()}
    control = np.asarray(by_name["P22+B"]["replicate_p1_payoffs"], dtype=np.float64)
    for name, score in by_name.items():
        p1 = 1 - score["p2_win_probability"]
        ci = score["p2_win_ci95"]
        row = f"{name}: {100*p1:.4f}% [{100*(1-ci[1]):.4f}, {100*(1-ci[0]):.4f}]"
        values = np.asarray(score["replicate_p1_payoffs"], dtype=np.float64)
        if name != "P22+B" and values.shape == control.shape:
            diffs = (values - control) / 2
            mean = diffs.mean()
            margin = 1.96 * diffs.std(ddof=1) / np.sqrt(len(diffs))
            row += (f"; vs P22+B {100*mean:+.4f} pp "
                    f"[{100*(mean-margin):+.4f}, {100*(mean+margin):+.4f}]")
        print(row)


if __name__ == "__main__":
    main()
