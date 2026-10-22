"""The plateau-forks main line on its own: A2 fork -> D -> D2M -> D4M -> D8M by total edges, with smoothed levels and the
J results, plus the forks from D8M checkpoints (W16, F480 and the 24M-edge two-suffix K24 early at 40,576; L6 at
43,648; S8X2 and K24 at 46,336) and CALL2 (from K24 early at 42,368) by edges and by training minutes.

Reads the same frozen files as ``plot_cfr69_plateau_forks.py``. Nothing here trains or evaluates.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from plot_cfr69_plateau_forks import (ARMS, D_FORKS, DATA, PRELIMINARY_GAMES, SOURCE, VS_J, end_labels,  # noqa: E402
                                      style)
from plot_cfr69_screen_allocation import FIGURES  # noqa: E402

# Main line: (arm, source arm, source iteration). D is drawn up to 41,000 even though D2M leaves it at 33,000.
MAIN = (("D", "A2_L3_FORK", 30000), ("D2M", "D", 33000), ("D4M", "D2M", 36500), ("D8M", "D4M", 38500))
# Forks in the dashboard colours: (label, colour, iteration they resume[, source arm if not D8M]).
NEW_FORKS = {
    "D8M": ("D8M: reference", "#c77605", 40576),
    "D8M_W16": ("W16 (ended)", "#174a8b", 40576),
    "D8M_F480": ("F480 (ended)", "#9b59b6", 40576),
    "D8M_L6": ("L6 (ended)", "#009e73", 43648),
    "S8X2": ("S8X2: 8M edges (stopped)", "#d1495b", 46336),
    "S8X2_K24": ("K24: 24M edges (stopped)", "#6c3ab2", 46336),
    "S8X2_K24_EARLY": ("K24 early: 24M edges (stopped)", "#008577", 40576),
    "S8X2_K24_CALL2": ("CALL2: exact CALL (stopped)", "#e69f00", 42368, "S8X2_K24_EARLY"),
}
# Forks that have ended are drawn faded so the others stand out.
STOPPED = {"D8M_W16", "D8M_F480", "D8M_L6"}
# Forks drawn on the main line too: (arm, source arm, source iteration).
MAIN_FORKS = (("S8X2", "D8M", 46336),)
NEW_FORK_ITERATION = 40576
PRE_FORK_FROM = 39936  # D8M snapshots drawn in grey before the fork
FORK_YLIM = (.081, .097)
SMOOTH = 5  # centred mean over this many neighbouring snapshots


def smooth(values, width=SMOOTH):
    """Centred moving mean; near the ends the window keeps only the snapshots that exist (the last point averages 3)."""
    half = width // 2
    out = []
    for i in range(len(values)):
        window = values[max(0, i - half):i + half + 1]
        out.append(sum(window) / len(window))
    return out


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10, "figure.facecolor": "white"})
    data = json.loads(DATA.read_text(encoding="utf-8"))
    arms = data["arms"]
    vs_j = json.loads(VS_J.read_text(encoding="utf-8"))["results"] if VS_J.exists() else []
    colors = {arm: spec[1] for arm, spec in {**ARMS, **D_FORKS}.items()}
    colors["S8X2"] = NEW_FORKS["S8X2"][1]
    figure = plt.figure(figsize=(17, 11.5))
    # Bottom row: two score panels, each followed by a blank column for its end labels.
    grid = figure.add_gridspec(2, 4, height_ratios=[1.1, 1], width_ratios=[1, .42, 1, .3], hspace=.32, wspace=0)
    main_axis = figure.add_subplot(grid[0, :3])
    edge_axis = figure.add_subplot(grid[1, 0])
    time_axis = figure.add_subplot(grid[1, 2])

    def row_at(arm, iteration):
        return next(row for row in arms[arm] if row["iteration"] == iteration)

    # Top: the main line by total edges, linear.
    axis = main_axis
    source = arms[SOURCE[0]]
    axis.plot([row["cumulative_edges"] / 1e9 for row in source], [row["score"] for row in source], "o--",
              color=SOURCE[2], markerfacecolor="white", markersize=4.5, linewidth=1.2)
    control = [row_at(SOURCE[0], 30000)] + arms["C"]
    axis.plot([row["cumulative_edges"] / 1e9 for row in control], [row["score"] for row in control], "-",
              color=colors["C"], linewidth=1.2, alpha=.7)
    axis.annotate("C: unchanged recipe\n(200k edges, 24 steps)", (control[-1]["cumulative_edges"] / 1e9,
                  control[-1]["score"]), xytext=(8, 0), textcoords="offset points", va="center", fontsize=8.5,
                  color="#3a4656")
    labels = {"D": "D: 1M edges", "D2M": "D2M: 2M edges", "D4M": "D4M: 4M edges", "D8M": "D8M: 8M edges",
              "S8X2": "S8X2: two suffixes"}
    # Where D2M's and D4M's end labels sit (data coordinates), clear of the lines that continue past them.
    placed = {"D2M": (33.5, .1005), "D4M": (43, .0975), "D8M": (80, .0935)}
    for arm, parent, iteration in MAIN + MAIN_FORKS:
        rows = [row_at(parent, iteration)] + arms[arm]
        x = [row["cumulative_edges"] / 1e9 for row in rows]
        y = [row["score"] for row in rows]
        axis.scatter(x[1:], y[1:], s=13, color=colors[arm], alpha=.35, linewidths=0, zorder=2)
        axis.plot(x, [y[0]] + smooth(y[1:]), "-", color=colors[arm], linewidth=2.4, zorder=3)
        axis.plot([x[0]], [y[0]], "o", color=colors[arm], markersize=6, markerfacecolor="white", zorder=4,
                  markeredgewidth=1.5)
        end = (x[-1], smooth(y[1:])[-1])
        if arm in placed:
            axis.annotate(labels[arm], end, xytext=placed[arm], va="center", fontsize=9, color="#1f2a37",
                          fontweight="bold", arrowprops={"arrowstyle": "-", "color": "#8a95a3", "linewidth": .8,
                                                         "shrinkA": 2, "shrinkB": 3})
        else:
            axis.annotate(labels[arm], end, xytext=(7, 0), textcoords="offset points", va="center", fontsize=9,
                          color="#1f2a37", fontweight="bold")
    # J results for policies on the main line, placed at their snapshot.
    for row in vs_j:
        if row["arm"] not in dict((arm, 0) for arm, _, _ in MAIN) and row["arm"] != "A2_L3_FORK":
            continue
        point = row_at(row["arm"], row["iteration"])
        x, y = point["cumulative_edges"] / 1e9, point["score"]
        axis.plot([x], [y], "D", color="white", markeredgecolor="#1f2a37", markersize=7, markeredgewidth=1.4,
                  zorder=5)
        axis.annotate(f"{100 * row['win_rate']:.2f}%", (x, y), xytext=(0, -16), textcoords="offset points",
                      ha="center", fontsize=8.5, color="#1f2a37",
                      bbox={"boxstyle": "round,pad=.2", "facecolor": "white", "edgecolor": "none", "alpha": .85},
                      zorder=6)
    first_fork = row_at("D8M", NEW_FORK_ITERATION)["cumulative_edges"] / 1e9
    axis.axvline(first_fork, color="#7d8794", linestyle=":", linewidth=1)
    axis.text(first_fork, .99, " W16, F480 and K24 early fork here; L6 at 43,648 (below)", transform=axis.get_xaxis_transform(), fontsize=8,
              color="#596577", va="top")
    for arm, parent, iteration in MAIN_FORKS:
        fork = row_at(parent, iteration)["cumulative_edges"] / 1e9
        axis.axvline(fork, color="#7d8794", linestyle=":", linewidth=1)
        axis.text(fork, .99, " S8X2 and K24 fork here", transform=axis.get_xaxis_transform(), fontsize=8, color="#596577",
                  va="top")
    last = max(row["cumulative_edges"] for arm in ("D8M",) + tuple(arm for arm, _, _ in MAIN_FORKS)
               for row in arms.get(arm, [])) / 1e9
    axis.set_xlim(5, last + 9)
    axis.set_ylim(.0795, .134)
    axis.set(xlabel="Total sampled own-claim edges (billions)", ylabel="Depth-one CALL score (lower is better)",
             title="The main line: each arm resumes the one before it, then keeps running")
    style(axis)

    # Bottom: the new forks from D8M at 40,576, drawn like the overview figure: every snapshot with its interval,
    # D8M before the fork in grey dashed, and end labels in a column right of each panel.
    origin = row_at("D8M", NEW_FORK_ITERATION)
    before = [row for row in arms["D8M"] if PRE_FORK_FROM <= row["iteration"] <= NEW_FORK_ITERATION]
    for axis, key in ((edge_axis, "edges"), (time_axis, "minutes")):
        def coords(rows):
            if key == "edges":
                return [row["cumulative_edges"] / 1e9 for row in rows]
            return [row["measured_training_min"] - origin["measured_training_min"] for row in rows]

        axis.errorbar(coords(before), [row["score"] for row in before],
                      yerr=[[row["score"] - row["low"] for row in before], [row["high"] - row["score"] for row in before]],
                      fmt="o--", color=SOURCE[2], ecolor=SOURCE[2], elinewidth=.8, capsize=2, markersize=4.5,
                      linewidth=1.3, markerfacecolor="white")
        ends = []
        for arm, (text, color, source_iteration, *source) in NEW_FORKS.items():
            if not arms.get(arm):
                continue
            rows = [row_at(source[0] if source else "D8M", source_iteration)] + [
                row for row in arms[arm] if row["iteration"] > source_iteration]
            x, y = coords(rows), [row["score"] for row in rows]
            # Single snapshots stay faint behind the smoothed line, which carries the trend.
            faded = arm in STOPPED
            for xi, row in zip(x[1:], rows[1:]):
                axis.errorbar([xi], [row["score"]], yerr=[[row["score"] - row["low"]], [row["high"] - row["score"]]],
                              fmt="o", color=color, ecolor=color, elinewidth=.7, capsize=0, markersize=3,
                              zorder=2, alpha=.12 if faded else .3,
                              markerfacecolor="white" if row["games_per_seat"] < PRELIMINARY_GAMES else color)
            line = [y[0]] + smooth(y[1:])
            axis.plot(x, line, "-", color=color, linewidth=1.4 if faded else 2.4, alpha=.45 if faded else 1,
                      zorder=3 if faded else 4)
            ends.append((line[-1], x[-1], text, arm == "D8M"))
        end_labels(axis, ends, gap=.052, ylim=FORK_YLIM)
        axis.axvline(coords([origin])[0], color="#7d8794", linestyle=":", linewidth=1)
        axis.text(coords([origin])[0], 1.0, f" fork at {NEW_FORK_ITERATION:,}", transform=axis.get_xaxis_transform(),
                  fontsize=8, color="#596577", va="top")
        for arm, parent, iteration in MAIN_FORKS:
            fork = coords([row_at(parent, iteration)])[0]
            axis.axvline(fork, color="#7d8794", linestyle=":", linewidth=1)
            axis.text(fork, 1.0, f" S8X2, K24 at {iteration:,}", transform=axis.get_xaxis_transform(), fontsize=8,
                      color="#596577", va="top")
        axis.set_ylabel("Depth-one CALL score (lower is better)")
        axis.set_ylim(*FORK_YLIM)
        style(axis)
    edge_axis.set(xlabel="Total sampled own-claim edges (billions)", title="New forks from D8M: score by total edges")
    time_axis.set(xlabel="Measured training minutes since the fork", title="The same forks: score by training time")
    time_axis.set_ylabel("")  # same scale as the left panel; the label would crowd its end labels

    fetched = data["fetched_utc"][8:10].lstrip("0") + " Oct " + data["fetched_utc"][11:16]
    figure.text(.5, .02, f"Top lines: centred mean of {SMOOTH} neighbouring snapshots (3 at the ends); dots: single "
                "snapshots (1B edges apart from D2M on, 0.5B for D). Open circles and dotted lines: fork points. "
                "Diamonds: policies played against J, with their win rate.\nGrey dashed: the A2 source run (top) and D8M before the "
                "fork (bottom). Bottom: lines are the same centred mean; faint points are single snapshots "
                "with 95% scoring intervals; faded lines, earlier forks that have ended. S8X2 and K24 use two continuations per claim;\n"
                "CALL2 resumes K24 early at 42,368 and averages CALL exactly over the opponent's hand at its first two opportunities.\n"
                f"K24's batch and LR forks are in cfr69_late_regret_batch_lr_forks.png. Scores: evaluator VM, {fetched} UTC. "
                "Minutes exclude O4 fitting and checkpoints.",
                ha="center", fontsize=9, color="#536175")
    figure.savefig(FIGURES / "cfr69_plateau_main_line.png", dpi=170, bbox_inches="tight")
    plt.close(figure)
    print("cfr69_plateau_main_line.png")


if __name__ == "__main__":
    main()
