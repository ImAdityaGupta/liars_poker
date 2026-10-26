"""Plot exact ending-decision distributions for B, M03+B, and M08+B."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.comparison.read_text(encoding="utf-8"))
    labels = ["B", "M03+B", "M08+B"]
    rows = np.array([
        [values[1], values[2], values[3], values[4], sum(values[5:])]
        for name in labels
        for values in [data["policies"][name]["terminal_by_p1_decision"]]
    ]) * 100
    print("policy,after_1,after_2,after_3,after_4,after_5_plus,reach_3_plus")
    for name, row in zip(labels, rows):
        print(f"{name}," + ",".join(f"{v:.3f}" for v in row) +
              f",{row[2:].sum():.3f}")

    plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 4.8),
                                  gridspec_kw={"width_ratios": [1.2, 0.9]})
    fig.suptitle("When games end by P1 decision number",
                 fontsize=15, fontweight="bold")
    decision_colors = ["#64748b", "#2563eb", "#0d9488", "#f59e0b", "#a855f7"]
    decision_labels = ["After 1st", "After 2nd", "After 3rd",
                       "After 4th", "After 5th or later"]
    y = np.arange(len(labels))
    left = np.zeros(len(labels))
    for column, (color, text_label) in enumerate(zip(decision_colors, decision_labels)):
        values = rows[:, column]
        ax0.barh(y, values, left=left, color=color, height=0.55,
                 label=text_label)
        for row_index, value in enumerate(values):
            if value >= 6:
                ax0.text(left[row_index] + value / 2, y[row_index],
                         f"{value:.1f}%", ha="center", va="center",
                         color="white", fontweight="bold", fontsize=9)
        left += values
    ax0.set_yticks(y, labels)
    ax0.invert_yaxis()
    ax0.set_xlim(0, 100)
    ax0.set_xlabel("Share of games (%)")
    ax0.set_title("All games")
    handles, legend_labels = ax0.get_legend_handles_labels()

    policy_colors = ["#64748b", "#2563eb", "#0d9488"]
    x = np.arange(3)
    width = 0.24
    for index, (name, color) in enumerate(zip(labels, policy_colors)):
        values = rows[index, 2:]
        positions = x + (index - 1) * width
        ax1.bar(positions, values, width=width, label=name, color=color)
        for position, value in zip(positions, values):
            if value >= 0.4:
                ax1.text(position, value + 0.3, f"{value:.1f}",
                         ha="center", fontsize=8, rotation=90)
    ax1.set_xticks(x, ["After 3rd", "After 4th", "After 5th+"])
    ax1.set_ylabel("Share of all games (%)")
    ax1.set_ylim(0, max(rows[:, 2:].max() * 1.23, 1))
    ax1.set_title("Later endings, enlarged")
    ax1.grid(axis="y", color="#e2e8f0")
    ax1.set_axisbelow(True)
    ax1.legend(frameon=False, loc="upper right")

    fig.legend(handles, legend_labels, ncol=5, loc="lower center",
               bbox_to_anchor=(0.5, 0.10), frameon=False, fontsize=9)
    fig.text(0.5, 0.025,
             f"{data['games_per_policy']:,} paired random streams per policy; "
             "each policy faces its own freshly built P2 depth-one responder.",
             ha="center", fontsize=9, color="#475569")
    fig.tight_layout(rect=(0, 0.19, 1, 0.94))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
