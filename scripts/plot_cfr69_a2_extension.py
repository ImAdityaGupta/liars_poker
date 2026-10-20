"""A2 (LR 1e-3) continued to 4B nominal edges: depth-one scores and head-to-head results against J.

Reads the frozen scores in ``docs/data/cfr69_unit_weight_trajectories_20261015.json`` and the
head-to-head results in ``docs/data/cfr69_unit_weight_vs_J_20261015.json``. Nothing here trains or evaluates.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from plot_cfr69_screen_allocation import FIGURES, UNIT_ARMS, UNIT_DATA, place_labels, UNIT_FORKS, unit_snapshots  # noqa: E402

VS_J = ROOT / "docs/data/cfr69_unit_weight_vs_J_20261015.json"
ARMS = ("W1-8", "A3_F48", "A2_L10", "A2_L3_FORK")
J_SCORE = 0.2505  # depth-one CALL score of J (June, 240 minutes), same scorer
# Label offsets (points) at each arm's last point, clear of the other lines.
OFFSETS = {"W1-8": (20, 28, "left"), "A3_F48": (10, -14, "left"), "A2_L10": (10, 14, "left"),
           "A2_L3_FORK": (10, 14, "left")}


def style(axis):
    axis.grid(color="#dfe4eb", linewidth=.7)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "figure.facecolor": "white"})
    unit = json.loads(UNIT_DATA.read_text(encoding="utf-8"))
    vs_j = json.loads(VS_J.read_text(encoding="utf-8"))["results"]
    figure, axes = plt.subplots(1, 3, figsize=(18, 5.6))
    figure.subplots_adjust(bottom=.2, wspace=.22)
    labels = []
    for arm in ARMS:
        text, color = UNIT_ARMS[arm]
        rows = unit_snapshots(unit, arm)
        hollow = "white" if arm.startswith("W") else color
        line = "--" if arm.startswith("W") else "-"
        for axis, key in zip(axes[:2], ("iteration", "measured_training_min")):
            x = [row[key] for row in rows]
            y = [row["score"] for row in rows]
            axis.errorbar(x, y, yerr=[[row["score"] - row["low"] for row in rows], [row["high"] - row["score"] for row in rows]],
                          fmt="o" + line, color=color, ecolor=color, elinewidth=.8, capsize=2, markersize=5,
                          linewidth=1.5, markerfacecolor=hollow)
            label = axis.annotate(text, (x[-1], y[-1]), xytext=(10, 0), textcoords="offset points",
                                  fontsize=8, color="#3a4656", va="center",
                                  arrowprops={"arrowstyle": "-", "color": "#8a95a5", "linewidth": .7,
                                              "shrinkA": 0, "shrinkB": 4})
            label.fixed = OFFSETS[arm]
            labels.append(label)
        games = [row for row in vs_j if row["arm"] == arm]
        if games and arm in UNIT_FORKS:
            parent, iteration = UNIT_FORKS[arm]
            games = [row for row in vs_j if row["arm"] == parent and row["iteration"] == iteration] + games
        if games:
            x = [row["iteration"] for row in games]
            y = [100 * row["win_rate"] for row in games]
            axes[2].errorbar(x, y, yerr=[[100 * (row["win_rate"] - row["low"]) for row in games],
                                         [100 * (row["high"] - row["win_rate"]) for row in games]],
                             fmt="o" + line, color=color, ecolor=color, elinewidth=.8, capsize=2, markersize=5,
                             linewidth=1.5, markerfacecolor=hollow)
            labels.append(axes[2].annotate(text, (x[-1], y[-1]), xytext=(10, 0), textcoords="offset points",
                                           fontsize=8, color="#3a4656", va="center"))
    for axis, xlabel in zip(axes[:2], ("CFR+ iteration (200k nominal edges each)", "Measured training minutes")):
        axis.axhline(J_SCORE, color="#7d8794", linestyle=":", linewidth=1)
        axis.text(.98, J_SCORE + .003, "J (June, 240 min): 0.250", transform=axis.get_yaxis_transform(),
                  ha="right", fontsize=8, color="#596577")
        axis.set(xlabel=xlabel, ylabel="Depth-one CALL score (lower is better)", ylim=(.12, .31))
        style(axis)
    axes[0].set_title("Score by iteration")
    axes[1].set_title("Score by training time")
    axes[2].axhline(50, color="#7d8794", linestyle=":", linewidth=1)
    axes[2].text(.98, 50.05, "even with J", transform=axes[2].get_yaxis_transform(), ha="right", fontsize=8,
                 color="#596577")
    axes[2].set(xlabel="CFR+ iteration", ylabel="Win rate against J, both seats (%)",
                title="Head to head against J")
    style(axes[2])
    for axis, room in zip(axes, (1.4, 1.4, 1.18)):
        axis.set_xlim(0, axis.get_xlim()[1] * room)
    place_labels(figure, labels)
    figure.text(.5, .02, "Left and middle: 95% scoring intervals. Right: 200 sampled trajectories per hand pair and "
                "seat (5.7M games per point); intervals cover claim sampling only. Hollow, dashed: Stage A W1-8. "
                "A2 and A3 refit Q every 500 iterations after 5,000; the fork continues A2 from 20,000 at LR 3e-4.", ha="center", fontsize=9, color="#536175")
    figure.savefig(FIGURES / "unit_weight_69_a2_extension.png", dpi=170, bbox_inches="tight")
    plt.close(figure)
    print("unit_weight_69_a2_extension.png")


if __name__ == "__main__":
    main()
