"""Per-iteration work figures for the two running 69-claim screens.

Reads the frozen per-iteration export ``docs/data/cfr69_screen_iterations_20261015.jsonl.gz``
(actual roots, sampled own-claim edges and timing for every logged iteration), the
per-block timing export ``docs/data/cfr69_screen_block_timing_20261015.json`` (O4,
checkpoint and arm-switch costs at each 500-iteration boundary) and the screen
colours from the allocation snapshot. Nothing here trains or evaluates.
"""

from __future__ import annotations

import collections
import gzip
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from plot_cfr69_screen_allocation import DATA as ALLOCATION, FIGURES, SCHEDULES, place_labels  # noqa: E402

ITERATIONS = ROOT / "docs/data/cfr69_screen_iterations_20261015.jsonl.gz"
BLOCKS = ROOT / "docs/data/cfr69_screen_block_timing_20261015.json"
GROUPS = (("First screen, LR 3e-4", lambda b, r: not b.startswith("N") and r == "L3"),
          ("First screen, LR 1e-4", lambda b, r: not b.startswith("N") and r == "L1"),
          ("Second screen (LR 3e-4 unless named)", lambda b, r: b.startswith("N")))
ORDER = ["A2", "A4", "A8", "B4", "B84", "B8", "C12", "C20", "C30",
         "N8Ref", "NFit48", "NFit96", "NLR6", "NLR10", "N12", "N16", "N24", "NP25", "NP50"]
PARTS = (("traversal_s", "Traversal", "#2a78d6"), ("regret_fit_s", "Regret fit", "#eb6834"),
         ("strategy_fit_s", "Online strategy fit", "#1baf7a"))
# From this time the second screen's remaining blocks ran at the first 5090's speed (about
# 5 ms per regret step instead of 13), so the second-5090 time bars use only earlier iterations.
SECOND_HOST_UNTIL = "2026-10-15T00:40"
AMORTISED = (("o4", "O4 average refit, amortised", "#eda100"),
             ("checkpoint", "Checkpoint write + arm switch, amortised", "#e87ba4"))


def load():
    lines = gzip.open(ITERATIONS, "rt", encoding="utf-8").read().splitlines()
    fields = json.loads(lines[0])["fields"]
    arms = collections.defaultdict(list)
    for line in lines[1:]:
        row = dict(zip(fields, json.loads(line)))
        row["roots"] = row["roots_p1"] + row["roots_p2"]
        row["edges"] = row["edges_p1"] + row["edges_p2"]
        row["edges_per_root"] = row["edges"] / row["roots"]
        arms[row["arm"]].append(row)
    for rows in arms.values():
        rows.sort(key=lambda row: row["iteration"])
    return arms


def boundary_costs():
    """Seconds per iteration spent at 500-iteration block boundaries, per arm.

    O4 is the snapshot's refit-and-publish time. Checkpoint is the rest of the gap
    between the block's last iteration and its snapshot (the pre-O4 rolling
    checkpoint). Switch is the gap from the snapshot to the next block's first
    iteration on the same GPU (process start and checkpoint restore).
    """
    data = json.loads(BLOCKS.read_text(encoding="utf-8"))
    costs = {}
    for screen in ("first", "second"):
        events = []
        for arm, record in data[screen].items():
            snaps = {snap["iteration"]: snap for snap in record["snapshots"]}
            for block in record["blocks"]:
                snap = snaps.get(block["last_it"]) if block["last_it"] % 500 == 0 else None
                events.append((block["first_utc"], arm, block, snap))
        events.sort(key=lambda event: event[0])
        parts = collections.defaultdict(lambda: collections.defaultdict(list))
        for index, (_, arm, block, snap) in enumerate(events):
            if snap is None:
                continue
            parts[arm]["o4"].append(snap["snapshot_s"])
            parts[arm]["checkpoint"].append(snap["utc"] - block["last_utc"] - snap["snapshot_s"])
            if index + 1 < len(events) and events[index + 1][0] - snap["utc"] < 3600:
                parts[arm]["switch"].append(events[index + 1][0] - snap["utc"])
        # Checkpoint and switch costs are operational, not recipe-specific, and a few
        # blocks include pauses for probes, so use the screen-wide medians for every arm.
        checkpoint = statistics.median(value for arm in parts.values() for value in arm["checkpoint"])
        switch = statistics.median(value for arm in parts.values() for value in arm["switch"])
        for arm, record in data[screen].items():
            last = max(block["last_it"] for block in record["blocks"])
            costs[arm] = {
                "o4": statistics.median(parts[arm]["o4"]) / 500,
                "checkpoint": (checkpoint + switch) / 500,
                "q": sum(value for value in record["q_fit_s"] if value) / last,
            }
    return costs


def smooth(values):
    """Centred running median whose width grows with the index (about 40%), capped at 51."""
    out = []
    for index in range(len(values)):
        half = min(25, int(index * 0.2))
        window = values[max(0, index - half): index + half + 1]
        out.append(statistics.median(window))
    return out


def style(axis, xlabel, ylabel, title):
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    axis.set(xscale="log", yscale="log", xlabel=xlabel, ylabel=ylabel, title=title)
    axis.grid(which="major", color="#dfe4eb", linewidth=.7)
    axis.grid(which="minor", color="#f0f2f5", linewidth=.4)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    def short(value, _):
        for factor, suffix in ((1e6, "M"), (1e3, "k")):
            if value >= factor:
                return f"{value / factor:g}{suffix}"
        return f"{value:g}"
    for scale in (axis.xaxis, axis.yaxis):
        scale.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        scale.set_major_formatter(FuncFormatter(short))
        scale.set_minor_formatter(NullFormatter())


def series_figure(arms, colors, key, name, ylabel, ylim, caption, reference=None, label=True):
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 3, figsize=(19, 6.6), sharey=True)
    figure.subplots_adjust(bottom=.16, wspace=.05)
    labels = []
    for axis, (title, member) in zip(axes, GROUPS):
        for arm, rows in sorted(arms.items()):
            base, rate = arm.rsplit("_", 1)
            x = [row["iteration"] for row in rows]
            y = smooth([row[key] for row in rows])
            if not member(base, rate):
                axis.plot(x, y, color="#cdd3dc", linewidth=.8, zorder=1)
                continue
            axis.plot(x, [row[key] for row in rows], color=colors[base], linewidth=.4, alpha=.18, zorder=2)
            axis.plot(x, y, color=colors[base], linewidth=1.6, zorder=3)
            if not label:
                continue
            labels.append(axis.annotate(SCHEDULES[base], (x[-1], y[-1]), xytext=(10, 0),
                                        textcoords="offset points", fontsize=7.5, color="#3a4656",
                                        va="center", zorder=4,
                                        arrowprops={"arrowstyle": "-", "color": "#8a95a5", "linewidth": .7,
                                                    "shrinkA": 0, "shrinkB": 3}))
        if reference:
            axis.axhline(reference[0], color="#596577", linestyle="--", linewidth=1, zorder=2)
            axis.annotate(reference[1], (1.3, reference[0]), xytext=(0, 5), textcoords="offset points",
                          fontsize=8, color="#596577")
        style(axis, "CFR+ iteration", ylabel if axis is axes[0] else "", title)
        axis.set_xlim(1, 9000)
        axis.set_ylim(*ylim)
    place_labels(figure, labels)
    figure.text(.5, .02, caption, ha="center", fontsize=9, color="#536175")
    figure.savefig(FIGURES / name, dpi=170, bbox_inches="tight")
    plt.close(figure)
    print(name)


def time_figure(arms, colors):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    costs = boundary_costs()
    figure, axes = plt.subplots(1, 2, figsize=(17, 7.8), gridspec_kw={"width_ratios": (18, 10)})
    figure.subplots_adjust(bottom=.15, wspace=.42, top=.86)
    screens = (("First 5090: 18 arms", lambda b: not b.startswith("N")),
               ("Second 5090: 10 arms", lambda b: b.startswith("N")))
    for axis, (title, member) in zip(axes, screens):
        names = sorted((arm for arm in arms if member(arm.rsplit("_", 1)[0])),
                       key=lambda a: (ORDER.index(a.rsplit("_", 1)[0]), a))
        for index, arm in enumerate(names):
            rows = arms[arm]
            if arm.startswith("N"):
                rows = [row for row in rows if row["utc"] < SECOND_HOST_UNTIL]
            tail = rows[-200:]
            left = 0
            for key, _, color in PARTS:
                value = statistics.median(row[key] for row in tail) * 1000
                axis.barh(index, value, left=left, height=.72, color=color, edgecolor="white", linewidth=1)
                left += value
            training = left
            for key, _, color in AMORTISED:
                value = costs[arm][key] * 1000
                axis.barh(index, value, left=left, height=.72, color=color, edgecolor="white", linewidth=1,
                          hatch="///")
                left += value
            axis.annotate(f"{left:.0f} ms · {1 - training / left:.0%} at block boundaries", (left, index),
                          xytext=(5, 0), textcoords="offset points", va="center", fontsize=7.5, color="#3a4656")
        tick_labels = []
        for arm in names:
            base, rate = arm.rsplit("_", 1)
            tick_labels.append(SCHEDULES[base] + (" · 1e-4" if rate == "L1" else " · 3e-4" if rate == "L3"
                                                  and not base.startswith("N") else ""))
        axis.set_yticks(range(len(names)), tick_labels, fontsize=8.5)
        axis.invert_yaxis()
        axis.set(title=title, xlabel="Wall time per iteration (ms)")
        axis.grid(axis="x", color="#dfe4eb", linewidth=.7)
        axis.set_axisbelow(True)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.tick_params(axis="y", length=0)
        axis.set_xlim(0, axis.get_xlim()[1] * 1.45)
    handles = [Patch(facecolor=color, label=label) for _, label, color in PARTS]
    handles += [Patch(facecolor=color, hatch="///", edgecolor="white", label=label) for _, label, color in AMORTISED]
    figure.legend(handles=handles, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(.5, .97), fontsize=9)
    figure.text(.5, .025, "Solid: median of each arm's latest 200 iterations (second 5090: latest before 00:40 UTC on 15 October, "
                "after which its remaining blocks ran at first-5090 speed).\nHatched: per-block costs (every 500 "
                "iterations) divided by 500: O4 per arm, checkpoint and switch as screen-wide medians. "
                "Q refits (about 1 ms per iteration on the first trainer, 6-13 ms on the second) are not drawn.\nHosts differ by about 2-3x, so compare arms within a panel.",
                ha="center", fontsize=9, color="#536175")
    figure.savefig(FIGURES / "natural_units_69_screens_iteration_time.png", dpi=170, bbox_inches="tight")
    plt.close(figure)
    print("natural_units_69_screens_iteration_time.png")


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                         "legend.fontsize": 9, "figure.facecolor": "white"})
    colors = json.loads(ALLOCATION.read_text(encoding="utf-8"))["colors"]
    arms = load()
    series_figure(arms, colors, "roots", "natural_units_69_screens_iteration_roots.png",
                  "Actual roots per iteration, both players", (40, 4000),
                  "Faint: every logged iteration. Solid: running median. Grey: all other arms. "
                  "Each player's roots keep the 1:4 split; the controller re-targets every five iterations.")
    series_figure(arms, colors, "edges", "natural_units_69_screens_iteration_edges.png",
                  "Sampled own-claim edges per iteration (achieved)", (4e4, 6e5),
                  "The controller aims for 200k edges per iteration; the achieved value scatters around it "
                  "because tree size varies from deal to deal. Arms are not labelled: after about 50 iterations they all overlap.",
                  reference=(2e5, "200k target"), label=False)
    series_figure(arms, colors, "edges_per_root", "natural_units_69_screens_iteration_breadth.png",
                  "Realised own-claim edges per root", (40, 6000),
                  "Edges per root is measured, not set: the expansion schedule fixes the caps, and the "
                  "current policy decides how long games last.")
    time_figure(arms, colors)


if __name__ == "__main__":
    main()
