"""Plateau forks from A2_L3_FORK at iteration 30,000, and later forks from D, D2M and D4M: depth-one scores by total edges
and by minutes since the fork, and play against J.

Reads the frozen evaluator scores in ``docs/data/cfr69_plateau_forks_20261016.json`` and, when present, the
head-to-head results in ``docs/data/cfr69_plateau_forks_vs_J_20261016.json``. Nothing here trains or evaluates.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from plot_cfr69_screen_allocation import FIGURES  # noqa: E402

DATA = ROOT / "docs/data/cfr69_plateau_forks_20261016.json"
VS_J = ROOT / "docs/data/cfr69_plateau_forks_vs_J_20261016.json"
FORK_ITERATION = 30000
# Dashboard colours (scripts/monitor_cfr69_allocation_calibration.py); the shared source run is grey.
ARMS = {
    "C": ("C: unchanged control", "#0072b2"),
    "F": ("F: 48 steps", "#e69f00"),
    "L": ("L: LR 1e-4", "#d55e00"),
    "LF": ("LF: LR 1e-4, 48 steps", "#7b61a8"),
    "M": ("M: 500k edges, 60 steps", "#cc79a7"),
    "DL": ("DL: 1M edges, 120 steps, LR 1e-4", "#333333"),
    "D": ("D: 1M edges, 120 steps", "#009e73"),
}
# Later forks, drawn from their source snapshot with square markers: (label, colour, source arm, source iteration).
D_FORKS = {
    "D24": ("D24: 1M edges, 24 steps", "#56b4e9", "D", 33000),
    "D10": ("D10: 1M edges, 120 steps, LR 1e-3", "#b85c38", "D", 33000),
    "D2M": ("D2M: 2M edges, 120 steps", "#8c56a1", "D", 33000),
    "D4M": ("D4M: 4M edges, 120 steps", "#142d5c", "D2M", 36500),
    "D8M": ("D8M: 8M edges, 120 steps", "#c77605", "D4M", 38500),
}
SOURCE = ("A2_L3_FORK", "Source: A2 fork, LR 3e-4", "#9aa5b4")
YLIM = (.082, .138)
PRELIMINARY_GAMES = 30000  # hollow markers: still being scored, fewer games per seat


def style(axis):
    axis.grid(color="#dfe4eb", linewidth=.7)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)


def end_labels(axis, ends, gap=.052, ylim=YLIM):
    """Label each line's last point in a column right of the plot, spread so no two labels touch."""
    low, high = ylim
    ends = sorted(ends, key=lambda end: end[0])
    spots = []
    for score, _, _, _ in ends:
        spot = (score - low) / (high - low)
        spots.append(max(spot, spots[-1] + gap) if spots else spot)
    overflow = spots[-1] - .97
    if overflow > 0:
        spots = [spot - overflow for spot in spots]
    for (score, x, text, bold), spot in zip(ends, spots):
        axis.annotate(text, (x, score), xytext=(1.02, spot), textcoords="axes fraction", va="center", fontsize=8,
                      color="#1f2a37" if bold else "#3a4656", fontweight="bold" if bold else "normal",
                      annotation_clip=False,
                      arrowprops={"arrowstyle": "-", "color": "#b3bcc8", "linewidth": .6, "shrinkA": 2, "shrinkB": 4,
                                  "relpos": (0, .5)})


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "figure.facecolor": "white"})
    data = json.loads(DATA.read_text(encoding="utf-8"))
    arms = data["arms"]
    origin = next(row for row in arms[SOURCE[0]] if row["iteration"] == FORK_ITERATION)
    vs_j = json.loads(VS_J.read_text(encoding="utf-8"))["results"] if VS_J.exists() else []
    # Blank columns hold the end labels of the two score panels and the third panel's tick labels.
    ratios = [1, .78, 1, 1.02, .62] if vs_j else [1, .78, 1, .55]
    figure, grid = plt.subplots(1, len(ratios), figsize=(25.5 if vs_j else 17, 5.8),
                                gridspec_kw={"width_ratios": ratios, "wspace": 0})
    for spacer in grid[1::2]:
        spacer.axis("off")
    axes = grid[0::2]
    figure.subplots_adjust(bottom=.2)

    def coords(rows, key):
        """Total sampled own-claim edges (billions) for the edge panel; minutes since the fork for the time panel."""
        if key == "edges":
            return [row["cumulative_edges"] / 1e9 for row in rows]
        return [row["measured_training_min"] - origin["measured_training_min"] for row in rows]

    for axis, key in zip(axes[:2], ("edges", "minutes")):
        rows = arms[SOURCE[0]]
        axis.errorbar(coords(rows, key), [row["score"] for row in rows],
                      yerr=[[row["score"] - row["low"] for row in rows], [row["high"] - row["score"] for row in rows]],
                      fmt="o--", color=SOURCE[2], ecolor=SOURCE[2], elinewidth=.8, capsize=2, markersize=4.5,
                      linewidth=1.3, markerfacecolor="white")
        axis.annotate(SOURCE[1], (coords(rows, key)[0], rows[0]["score"]), xytext=(0, 14), textcoords="offset points",
                      fontsize=8, color="#596577", ha="left")
        ends = []
        for arm, (text, color) in ARMS.items():
            rows = [origin] + arms[arm]
            x, y = coords(rows, key), [row["score"] for row in rows]
            focus = arm in ("D", "C")
            axis.plot(x, y, "-", color=color, linewidth=2.4 if arm == "D" else 1.4, zorder=3 if focus else 2,
                      alpha=1 if focus else .85)
            for xi, row in zip(x[1:], rows[1:]):
                axis.errorbar([xi], [row["score"]], yerr=[[row["score"] - row["low"]], [row["high"] - row["score"]]],
                              fmt="o", color=color, ecolor=color, elinewidth=.8, capsize=2,
                              markersize=5.5 if focus else 4.5, zorder=4 if focus else 3,
                              alpha=1 if focus else .85,
                              markerfacecolor="white" if row["games_per_seat"] < PRELIMINARY_GAMES else color)
            ends.append((y[-1], x[-1], text, arm == "D"))
        for arm, (text, color, source, source_iteration) in D_FORKS.items():
            if not arms.get(arm):
                continue
            rows = [next(row for row in arms[source] if row["iteration"] == source_iteration)] + arms[arm]
            x, y = coords(rows, key), [row["score"] for row in rows]
            axis.plot(x, y, "-", color=color, linewidth=1.4, zorder=2, alpha=.9)
            for xi, row in zip(x[1:], rows[1:]):
                axis.errorbar([xi], [row["score"]], yerr=[[row["score"] - row["low"]], [row["high"] - row["score"]]],
                              fmt="s", color=color, ecolor=color, elinewidth=.8, capsize=2, markersize=4.5, zorder=3,
                              alpha=.9, markerfacecolor="white" if row["games_per_seat"] < PRELIMINARY_GAMES else color)
            ends.append((y[-1], x[-1], text, False))
        end_labels(axis, ends)
        fork_x = coords([origin], key)[0]
        axis.axvline(fork_x, color="#7d8794", linestyle=":", linewidth=1)
        axis.text(fork_x, 1.0, " fork at 30,000", transform=axis.get_xaxis_transform(), fontsize=8, color="#596577",
                  va="top")
        axis.set_ylabel("Depth-one CALL score (lower is better)")
        axis.set_ylim(*YLIM)
        style(axis)
    axes[0].set(xlabel="Total sampled own-claim edges (billions, log scale)", title="Score by total edges")
    axes[1].set(xlabel="Measured training minutes since the fork", title="Score by extra training time")
    axes[0].set_xscale("log")
    drawn = [arms[arm] for arm in (SOURCE[0], *ARMS, *D_FORKS) if arm in arms]  # later forks have their own figure
    last_edges = max(row["cumulative_edges"] for rows in drawn for row in rows) / 1e9
    axes[0].set_xlim(4.3, last_edges * 1.04)
    edge_ticks = [tick for tick in (5, 6, 7, 8, 9, 10, 12, 14, 17, 20, 25, 30, 40, 50, 70, 90) if tick <= last_edges * 1.04]
    axes[0].set_xticks(edge_ticks, [f"{tick:g}" for tick in edge_ticks])
    axes[0].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    last_minutes = max(row["measured_training_min"] for rows in drawn for row in rows) - origin["measured_training_min"]
    axes[1].set_xlim(-38, max(100, last_minutes + 8))
    if vs_j:
        axis = axes[2]
        for position, row in enumerate(vs_j):
            color = {**ARMS, **D_FORKS}.get(row["arm"], (None, SOURCE[2]))[1]
            axis.errorbar([100 * row["win_rate"]], [position], xerr=[[100 * (row["win_rate"] - row["low"])],
                                                                   [100 * (row["high"] - row["win_rate"])]],
                          fmt="o", color=color, markersize=7, capsize=3)
            axis.annotate(f"{100 * row['win_rate']:.2f}%", (100 * row["win_rate"], position), xytext=(0, 9),
                          textcoords="offset points", ha="center", fontsize=8, color="#3a4656")
        axis.set_yticks(range(len(vs_j)), [row["label"] for row in vs_j], fontsize=8.5)
        axis.set_ylim(-.6, len(vs_j) - .4)
        axis.invert_yaxis()
        axis.set(xlabel="Win rate against J, both seats (%)", title="Head to head against J")
        style(axis)
        axis.grid(axis="y", visible=False)
    fetched = data["fetched_utc"][8:10].lstrip("0") + " Oct " + data["fetched_utc"][11:16]
    figure.text(.5, .02, "Circles resume A2_L3_FORK's iteration-30,000 checkpoint; squares resume D's iteration-33,000 "
                "checkpoint (D24, D10, D2M), D2M's iteration-36,500 checkpoint (D4M) or D4M's iteration-38,500 checkpoint (D8M).\n"
                f"Scores: evaluator VM, {fetched} UTC, 95% scoring intervals. Minutes exclude O4 fitting and checkpoints. "
                "Grey dashed: the source run before the fork. Hollow: fewer than 30,000 games per seat so far.",
                ha="center", fontsize=9, color="#536175")
    figure.savefig(FIGURES / "cfr69_plateau_forks.png", dpi=170, bbox_inches="tight")
    plt.close(figure)
    print("cfr69_plateau_forks.png")


if __name__ == "__main__":
    main()
