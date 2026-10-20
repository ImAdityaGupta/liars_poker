"""The late regret batch and learning-rate forks: S8X2_K24 (control), B16, L1 and B16_L1, all resuming K24's pinned
iteration-46,593 checkpoint. Score by extra edges and by training minutes, and paired differences from the control.

Reads the frozen ``docs/data/cfr69_plateau_forks_20261016.json``. Nothing here trains or evaluates.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from plot_cfr69_plateau_forks import DATA, PRELIMINARY_GAMES, end_labels, style  # noqa: E402
from plot_cfr69_plateau_main_line import smooth  # noqa: E402
from plot_cfr69_screen_allocation import FIGURES  # noqa: E402

CONTROL = "S8X2_K24"
SOURCE_ITERATION = 46592  # K24's snapshot at the pinned 46,593 checkpoint
# Dashboard colours: (label, colour).
ARMS = {
    CONTROL: ("Control", "#6c3ab2"),
    "S8X2_K24_B16": ("B16: 16,384 rows", "#0072b2"),
    "S8X2_K24_L1": ("L1: LR 1e-4", "#d55e00"),
    "S8X2_K24_B16_L1": ("B16_L1: both", "#009e73"),
}
YLIM = (.0825, .0895)
WINDOW = "[46656..47232]x10"
LAST5 = "[46976..47232]x5"


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "figure.facecolor": "white"})
    data = json.loads(DATA.read_text(encoding="utf-8"))
    arms = data["arms"]
    origin = next(row for row in arms[CONTROL] if row["iteration"] == SOURCE_ITERATION)
    before = [row for row in arms[CONTROL] if row["iteration"] <= SOURCE_ITERATION]
    figure = plt.figure(figsize=(17, 5.6))
    # Each score panel is followed by a blank column for its end labels.
    grid = figure.add_gridspec(1, 6, width_ratios=[1, .42, 1, .42, .95, .02], wspace=0)
    edge_axis = figure.add_subplot(grid[0, 0])
    time_axis = figure.add_subplot(grid[0, 2])
    diff_axis = figure.add_subplot(grid[0, 4])

    for axis, key in ((edge_axis, "edges"), (time_axis, "minutes")):
        def coords(rows):
            if key == "edges":
                return [(row["cumulative_edges"] - origin["cumulative_edges"]) / 1e9 for row in rows]
            return [row["measured_training_min"] - origin["measured_training_min"] for row in rows]

        axis.errorbar(coords(before), [row["score"] for row in before],
                      yerr=[[row["score"] - row["low"] for row in before], [row["high"] - row["score"] for row in before]],
                      fmt="o--", color="#9aa5b4", ecolor="#9aa5b4", elinewidth=.8, capsize=2, markersize=4.5,
                      linewidth=1.3, markerfacecolor="white")
        ends = []
        for arm, (text, color) in ARMS.items():
            rows = [origin] + [row for row in arms[arm] if row["iteration"] > SOURCE_ITERATION]
            x, y = coords(rows), [row["score"] for row in rows]
            for xi, row in zip(x[1:], rows[1:]):
                axis.errorbar([xi], [row["score"]], yerr=[[row["score"] - row["low"]], [row["high"] - row["score"]]],
                              fmt="o", color=color, ecolor=color, elinewidth=.7, capsize=0, markersize=3.5, zorder=2,
                              alpha=.35, markerfacecolor="white" if row["games_per_seat"] < PRELIMINARY_GAMES else color)
            line = [y[0]] + smooth(y[1:])
            axis.plot(x, line, "-", color=color, linewidth=2.4, zorder=4)
            ends.append((line[-1], x[-1], text, arm == CONTROL))
        end_labels(axis, ends, gap=.075, ylim=YLIM)
        axis.axvline(0, color="#7d8794", linestyle=":", linewidth=1)
        axis.text(0, 1.0, f" fork at {SOURCE_ITERATION + 1:,}", transform=axis.get_xaxis_transform(), fontsize=8,
                  color="#596577", va="top")
        axis.set_ylim(*YLIM)
        style(axis)
    edge_axis.set(xlabel="Sampled own-claim edges since the fork (billions)",
                  ylabel="Depth-one CALL score (lower is better)", title="Score by extra edges")
    time_axis.set(xlabel="Measured training minutes since the fork", title="Score by training time")

    # Right: paired differences from the control over the same snapshots.
    rows = {(row["a"], row["b"]): row for row in data["paired_differences"]["rows"] if "seat" not in row}
    labels, ticks = [], []
    position = 0
    for arm in ("S8X2_K24_B16", "S8X2_K24_L1", "S8X2_K24_B16_L1"):
        color = ARMS[arm][1]
        for window, name, marker in ((WINDOW, "all 10 snapshots", "o"), (LAST5, "last 5", "s")):
            row = rows[(arm + "@" + window, CONTROL + "@" + window)]
            diff_axis.errorbar([row["diff"]], [position], xerr=[[row["diff"] - row["lo"]], [row["hi"] - row["diff"]]],
                               fmt=marker, color=color, ecolor=color, elinewidth=1.6, capsize=3, markersize=6)
            diff_axis.annotate(f"{row['diff']:+.4f}", (row["hi"], position), xytext=(5, 0), textcoords="offset points",
                               va="center", fontsize=8, color="#3a4656")
            labels.append(f"{ARMS[arm][0].split(':')[0]}, {name}")
            ticks.append(position)
            position += 1
        position += .6
    diff_axis.axvline(0, color="#7d8794", linewidth=1)
    diff_axis.set_yticks(ticks, labels)
    diff_axis.yaxis.tick_right()
    diff_axis.invert_yaxis()
    diff_axis.set_xlim(-.0019, .0011)
    diff_axis.set_xticks([-.0015, -.001, -.0005, 0, .0005, .001], ["", "-0.001", "", "0", "", "+0.001"])
    diff_axis.set(xlabel="Arm minus control, same snapshots (negative is better)",
                  title="Paired difference from the control")
    style(diff_axis)
    diff_axis.spines["right"].set_visible(True)
    diff_axis.spines["left"].set_visible(False)

    fetched = data["fetched_utc"][8:10].lstrip("0") + " Oct " + data["fetched_utc"][11:16]
    figure.text(.5, -.06, "All four arms resume S8X2_K24's pinned checkpoint at iteration 46,593 (control: regret batch 4,096 and LR 3e-4; 24M edges per iteration, two "
                "continuations per claim, 120 regret steps) and stop at 47,232; one O4 snapshot every 64 iterations.\n"
                "Lines: centred mean of 5 neighbouring snapshots (3 at the ends); faint points: single snapshots with 95% "
                "scoring intervals. Grey dashed: the control before the fork. Right: per-game paired differences on "
                "common seed-417 games,\n95% intervals for evaluation noise only. "
                f"Scores: evaluator VM, {fetched} UTC. Minutes exclude O4 fitting and checkpoints.",
                ha="center", fontsize=9, color="#536175")
    figure.savefig(FIGURES / "cfr69_late_regret_batch_lr_forks.png", dpi=170, bbox_inches="tight")
    plt.close(figure)
    print("cfr69_late_regret_batch_lr_forks.png")


if __name__ == "__main__":
    main()
