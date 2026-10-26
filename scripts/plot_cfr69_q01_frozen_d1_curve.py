"""Plot Q01 snapshots against optimized early P1 play plus fixed final D1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--curve", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    points = sorted(json.loads(args.curve.read_text())["points"],
                    key=lambda point: point["iteration"])
    updates = np.array([point["iteration"] for point in points])
    wins = np.array([point["p2_win"] * 100 for point in points])
    lows = np.array([point["p2_win_ci95"][0] * 100 for point in points])
    highs = np.array([point["p2_win_ci95"][1] * 100 for point in points])
    predicted = np.array([point["saved_leaf_p2_win"] * 100 for point in points])

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, ax = plt.subplots(figsize=(10, 5.7), layout="constrained")
    fig.patch.set_facecolor("#f8fafc")
    ax.set_facecolor("#f8fafc")
    ax.fill_between(updates, lows, highs, color="#d67745", alpha=.17,
                    label="95% game-sampling interval")
    ax.plot(updates, wins, color="#bd5b28", linewidth=2.7, marker="o",
            markersize=6.5, label="Whole-game replay")
    ax.plot(updates, predicted, color="#4b698a", linewidth=1.8,
            marker="s", markersize=4.5, linestyle="--",
            label="Saved continuation-table estimate")
    ax.set_xticks(updates)
    ax.set_xlabel("Q01 CFR+ update")
    ax.set_ylabel("P2 win rate (%)")
    ax.set_title("Q01 checkpoints against fixed D1(Q01-final) continuation",
                 loc="left", fontsize=14, fontweight="bold", pad=18)
    ax.grid(axis="y", color="#dce4ed", linewidth=.9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper right")
    ax.text(.0, -.19,
            "P1 early play is optimized separately for each checkpoint; later P1 decisions use the same final Q01 D1 responder.\n"
            "65,536 replayed games per checkpoint; 524,288 at update 2,000. Higher is better for P2.",
            transform=ax.transAxes, color="#4d5a68", fontsize=9,
            va="top")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(args.output)


if __name__ == "__main__":
    main()
