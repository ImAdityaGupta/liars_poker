"""Allocation figures for the two running 69-claim screens (fixed 200k edges/update).

``--fetch`` reads the live port-18783 dashboard once and freezes 500-iteration
window work totals plus depth-one CALL scores to ``docs/data``. Without it, the
figures rebuild from that frozen file. Nothing here trains or evaluates.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/data/cfr69_screen_allocation_20261015.json"
# Stage A and the unit-weight overnight arms, frozen from the trainer's run directories
# (actual cumulative sampled edges at each O4 snapshot, plus its depth-one CALL score).
UNIT_DATA = ROOT / "docs/data/cfr69_unit_weight_trajectories_20261015.json"
FIGURES = ROOT / "docs/figures"
BLOCK = 500

SCHEDULES = {
    "A2": "full/2/2", "A4": "full/4/2", "A8": "full/8/2", "B4": "full/4/4",
    "B84": "full/8/4", "B8": "full/8/8", "C12": "full/12/6/2", "C20": "full/20/10/2",
    "C30": "full/30/15/2", "N8Ref": "full/8/8 ref", "N12": "full/12/12",
    "N16": "full/16/16", "N24": "full/24/24", "NP25": "25% of remaining",
    "NP50": "50% of remaining", "NFit48": "full/8/8, 48 steps", "NFit96": "full/8/8, 96 steps",
    "NLR6": "full/8/8, LR 6e-4", "NLR10": "full/8/8, LR 1e-3",
}
# Unit-weight arms: labels and dashboard colours (scripts/monitor_cfr69_allocation_calibration.py).
UNIT_ARMS = {
    "W1-8": ("W1-8: full/8/8", "#0072b2"), "Wsqrt-8": ("Wsqrt-8: full/8/8, √ weights", "#d55e00"),
    "W1-42": ("W1-42: full/4/2", "#009e73"), "A9_E1M_F48": ("A9: 1M edges/iteration, 48 steps", "#1b9e77"),
    "A8_Q2": ("A8: +2 Q-ranked claims", "#d95f02"), "A7_12_12": ("A7: full/12/12", "#7570b3"),
    "A6_8_4": ("A6: full/8/4", "#e7298a"), "A5_L6_F48": ("A5: LR 6e-4, 48 steps", "#66a61e"),
    "A4_F96": ("A4: 96 steps", "#e6ab02"), "A3_F48": ("A3: 48 steps", "#a6761d"),
    "A2_L10": ("A2: LR 1e-3", "#1f78b4"), "A1_L6": ("A1: LR 6e-4", "#b15928"),
    "A2_L3_FORK": ("A2 fork: LR 3e-4 from 20k", "#33a02c"),
}
# Forks resume from a parent's checkpoint; their line starts at the parent's snapshot at the fork iteration.
UNIT_FORKS = {"A2_L3_FORK": ("A2_L10", 20000)}


def unit_snapshots(unit, arm):
    """Scored snapshots of one unit-weight arm, with a fork's parent point prepended."""
    rows = unit["arms"][arm]["snapshots"]
    if arm in UNIT_FORKS:
        parent, iteration = UNIT_FORKS[arm]
        rows = [p for p in unit["arms"][parent]["snapshots"] if p["iteration"] == iteration] + rows
    return rows
# The 1B snapshots crowd together; stack those labels in a column below-left of the cluster.
UNIT_LABEL_OFFSETS = {"A6_8_4": (-45, -25, "right"), "A8_Q2": (-45, -25, "right"),
                      "A5_L6_F48": (-45, -29, "right"), "A1_L6": (-45, -33, "right"),
                      "A2_L10": (10, 7, "left"), "A4_F96": (12, -19, "left"), "A3_F48": (10, -8, "left"),
                      "A9_E1M_F48": (10, 0, "left"), "A7_12_12": (10, 11, "left"),
                      # The Stage A arms end among the continued A2/A3 lines; label them in the open space above.
                      "W1-42": (26, 16, "left"), "Wsqrt-8": (39, 18, "left"), "W1-8": (16, 30, "left")}


def in_screens(arm):
    """Only the two expansion/fitting screens; later experiments (for example W*) are excluded."""
    return arm.rsplit("_", 1)[0] in SCHEDULES


def fetch(url):
    with urlopen(url, timeout=900) as response:
        live = json.load(response)
    training = live["training"]
    training["rows"] = [row for row in training["rows"] if in_screens(row["arm"])]
    training["evaluation"]["results"] = [row for row in training["evaluation"]["results"]
                                         if in_screens(row["arm"])]
    training["summaries"] = [row for row in training["summaries"] if in_screens(row["arm"])]
    totals = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0, 0]))
    for row in training["rows"]:
        block = math.ceil(row["iteration"] / BLOCK) * BLOCK
        window = totals[row["arm"]][block]
        window[0] += 1
        window[1] += row["edges"]
        window[2] += row["roots_total"]
    windows = {arm: [{"end": end, "iterations": n, "edges": edges, "roots": roots}
                     for end, (n, edges, roots) in sorted(blocks.items())]
               for arm, blocks in totals.items()}
    scores = [{key: row[key] for key in ("arm", "snapshot", "exploitability_estimate", "low", "high",
                                         "games_per_seat")}
              for row in training["evaluation"]["results"] if row["snapshot"].endswith("i")]
    progress = {row["arm"]: {"iteration": row["iteration"],
                             "measured_training_min": row["measured_training_s"] / 60}
                for row in training["summaries"] if row.get("iteration")}
    frozen = {"fetched_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "source": url, "block_iterations": BLOCK, "windows": windows,
              "scores": scores, "progress": progress, "colors": live["colors"]}
    DATA.write_text(json.dumps(frozen, indent=1) + "\n", encoding="utf-8")
    print(f"froze {len(windows)} arms, {len(scores)} scores -> {DATA.relative_to(ROOT)}")


def load():
    frozen = json.loads(DATA.read_text(encoding="utf-8"))
    points = collections.defaultdict(dict)
    for arm, blocks in frozen["windows"].items():
        cumulative = 0
        for window in blocks:
            cumulative += window["edges"]
            if window["iterations"] < BLOCK * 0.9:
                continue  # skip a block still in progress
            points[arm][window["end"]] = {
                "cumulative_edges": cumulative,
                "edges_per_root": window["edges"] / window["roots"],
                "roots_per_iteration": window["roots"] / window["iterations"],
                "edges_per_iteration": window["edges"] / window["iterations"],
            }
    for row in frozen["scores"]:
        point = points[row["arm"]].get(int(row["snapshot"][:-1]))
        if point is not None:
            point.update(score=row["exploitability_estimate"], low=row["low"], high=row["high"])
    return frozen, points


def plot(frozen, points):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                         "legend.fontsize": 9, "figure.facecolor": "white"})
    colors = frozen["colors"]

    def setup(axis, title, xlabel, ylabel, logy=True):
        axis.set(xscale="log", yscale="log" if logy else "linear", title=title, xlabel=xlabel, ylabel=ylabel)
        axis.grid(which="major", color="#dfe4eb", linewidth=.7)
        axis.grid(which="minor", color="#eef1f5", linewidth=.4)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        scales = (axis.xaxis, axis.yaxis) if logy else (axis.xaxis,)
        for scale in scales:
            scale.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
            scale.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e3:g}k" if v >= 1e3 else f"{v:g}"))
            scale.set_minor_locator(LogLocator(base=10, subs=(3, 4, 6, 7, 8, 9)))
            scale.set_minor_formatter(NullFormatter())

    def save(figure, name, caption):
        figure.text(.5, .01, caption, ha="center", fontsize=9, color="#536175")
        figure.savefig(FIGURES / name, dpi=170, bbox_inches="tight")
        plt.close(figure)
        print(name)

    def declutter(figure, labels):
        """Give each label the first nearby position clear of other labels and of every marker."""
        from matplotlib.text import Text
        from matplotlib.transforms import Bbox
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        markers = [Bbox.from_extents(x - 6, y - 6, x + 6, y + 6)
                   for label in labels for x, y in [label.axes.transData.transform(label.xy)]]
        candidates = [(12, 0, "left"), (12, 9, "left"), (12, -9, "left"), (-12, 0, "right"),
                      (-12, 9, "right"), (-12, -9, "right"), (12, 18, "left"), (12, -18, "left"),
                      (-12, 18, "right"), (-12, -18, "right"), (0, 16, "center"), (0, -16, "center"),
                      (14, 28, "left"), (14, -28, "left"), (-14, 28, "right"), (-14, -28, "right")]
        placed = []
        for label in sorted(labels, key=lambda a: (not hasattr(a, "fixed"), a.xy[0])):
            if hasattr(label, "fixed"):
                label.set_position(label.fixed[:2])
                label.set_ha(label.fixed[2])
                placed.append(Text.get_window_extent(label, renderer))
                continue
            area = label.axes.get_window_extent(renderer)
            for dx, dy, ha in candidates:
                label.set_position((dx, dy))
                label.set_ha(ha)
                box = Text.get_window_extent(label, renderer).expanded(1.03, 1.15)
                inside = area.contains(box.x0, box.y0) and area.contains(box.x1, box.y1)
                if inside and not any(box.overlaps(o) for o in placed + markers):
                    break
            else:
                label.set_position((12, 0))
                label.set_ha("left")
            placed.append(Text.get_window_extent(label, renderer))

    def annotate(axis, text, xy, offset):
        return axis.annotate(text, xy, xytext=offset, textcoords="offset points", fontsize=7.5,
                             color="#3a4656", va="center",
                             arrowprops={"arrowstyle": "-", "color": "#8a95a5", "linewidth": .7,
                                         "shrinkA": 0, "shrinkB": 4})

    fixed = {(1000, "NFit48_L3"): (-12, 0, "right"), (1000, "NP25_L3"): (12, 12, "left")}

    def label_of(arm):
        base, rate = arm.rsplit("_", 1)
        return base, rate

    screens = (("First screen: nine schedules × LR 1e-4 / 3e-4", lambda b: not b.startswith("N")),
               ("Second screen: wider expansion, fitting and LR (all LR 3e-4 unless named)",
                lambda b: b.startswith("N")))

    # Figure 1: deals versus breadth at a fixed edge budget.
    figure, axes = plt.subplots(1, 2, figsize=(15, 6.2), sharey=True)
    figure.subplots_adjust(bottom=.16, wspace=.08)
    labels = []
    variants = {"NFit48", "NFit96", "NLR6", "NLR10"}
    for axis, (title, member) in zip(axes, screens):
        for arm in sorted(points):
            base, rate = label_of(arm)
            if not member(base):
                continue
            series = [points[arm][end] for end in sorted(points[arm])]
            color = colors[base]
            hollow = rate == "L1"
            axis.plot([p["edges_per_root"] for p in series], [p["roots_per_iteration"] for p in series],
                      color=color, linewidth=1.2, alpha=.55 if hollow else .9,
                      linestyle="--" if hollow else "-")
            axis.plot([p["edges_per_root"] for p in series], [p["roots_per_iteration"] for p in series],
                      "o", markersize=4, color=color, markerfacecolor="white" if hollow else color)
            last = series[-1]
            if not hollow and base not in variants:
                text = ("full/8/8 (ref, 48/96 steps, LR 6e-4/1e-3)" if base == "N8Ref" else SCHEDULES[base])
                labels.append(annotate(axis, text, (last["edges_per_root"], last["roots_per_iteration"]),
                                       (14, 6)))
        setup(axis, title, "Own-claim edges / root (500-iteration window)",
              "Roots / iteration, both players (500-iteration window)")
    xlim = (60, 1600)
    for axis in axes:
        axis.set_xlim(xlim)
        axis.set_ylim(120, 3000)
        axis.plot(xlim, [2e5 / x for x in xlim], ":", color="#7d8794", linewidth=1)
        axis.annotate("200k edges / iteration", (950, 2e5 / 950), xytext=(4, 4),
                      textcoords="offset points", fontsize=8, color="#596577", ha="left", va="bottom",
                      rotation=-33, rotation_mode="anchor")
    declutter(figure, labels)
    save(figure, "natural_units_69_screens_allocation.png",
         "Each line joins one arm's 500-iteration windows; labels mark the latest. "
         "Filled: LR 3e-4 (or as named); hollow and dashed: LR 1e-4. Dotted diagonal: 200k edges per iteration.")

    # Figure 2: quality against breadth per deal, at equal iterations (equal edges).
    panels = ((2000, screens[0]), (1500, screens[1]), (1000, screens[1]))
    figure, axes = plt.subplots(1, 3, figsize=(18, 6.2), sharey=True)
    figure.subplots_adjust(bottom=.16, wspace=.06)
    labels = []
    for axis, (end, (title, member)) in zip(axes, panels):
        for arm in sorted(points):
            base, rate = label_of(arm)
            point = points[arm].get(end)
            if not member(base) or not point or "score" not in point:
                continue
            hollow = rate == "L1"
            color = colors[base]
            axis.errorbar(point["edges_per_root"], point["score"],
                          yerr=[[point["score"] - point["low"]], [point["high"] - point["score"]]],
                          fmt="o", markersize=6, color=color, ecolor=color, elinewidth=.9, capsize=2,
                          markerfacecolor="white" if hollow else color)
            text = SCHEDULES[base] + (" · 1e-4" if hollow else "")
            label = annotate(axis, text, (point["edges_per_root"], point["score"]), (12, 0))
            if (end, arm) in fixed:
                label.fixed = fixed[end, arm]
            labels.append(label)
        edges = end * 200_000
        setup(axis, f"{title.split(':')[0]} at {end:,} iterations (≈{edges / 1e6:.0f}M edges)",
              "Own-claim edges / root (window ending at the snapshot)", "Depth-one CALL score (lower is better)",
              logy=True)
        axis.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8, 9)))
        axis.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
        axis.set_xlim(60, 1600)
    declutter(figure, labels)
    save(figure, "natural_units_69_screens_quality.png",
         "Equal iterations means ≈ equal own-claim edges here (200k per iteration). "
         "Bars: 95% Monte Carlo scoring intervals only. Filled: LR 3e-4 unless named; hollow: LR 1e-4.")


def place_labels(figure, labels):
    """Give each label the first nearby position clear of other labels and of every marker."""
    from matplotlib.text import Text
    from matplotlib.transforms import Bbox
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    markers = [Bbox.from_extents(x - 6, y - 6, x + 6, y + 6)
               for label in labels for x, y in [label.axes.transData.transform(label.xy)]]
    candidates = [(10, 0, "left"), (10, 8, "left"), (10, -8, "left"), (10, 16, "left"), (10, -16, "left"),
                  (-10, 0, "right"), (-10, 8, "right"), (-10, -8, "right"), (24, 0, "left"),
                  (24, 12, "left"), (24, -12, "left"), (10, 26, "left"), (10, -26, "left"),
                  (-10, 18, "right"), (-10, -18, "right"), (36, 20, "left"), (36, -20, "left")]
    placed = []
    for label in sorted(labels, key=lambda a: (not hasattr(a, "fixed"), a.xy[0], a.xy[1])):
        if hasattr(label, "fixed"):
            label.set_position(label.fixed[:2])
            label.set_ha(label.fixed[2])
            placed.append(Text.get_window_extent(label, renderer))
            continue
        area = label.axes.get_window_extent(renderer)
        for dx, dy, ha in candidates:
            label.set_position((dx, dy))
            label.set_ha(ha)
            box = Text.get_window_extent(label, renderer).expanded(1.03, 1.15)
            inside = area.contains(box.x0, box.y0) and area.contains(box.x1, box.y1)
            if inside and not any(box.overlaps(o) for o in placed + markers):
                break
        else:
            label.set_position((10, 0))
            label.set_ha("left")
        placed.append(Text.get_window_extent(label, renderer))


def plot_trajectories(frozen, points, xkey="cumulative_edges"):
    """Every scored policy joined over training; each panel highlights one group.

    ``xkey`` is cumulative edges (equal-work slices) or the window's edges per root
    (how each arm's breadth and quality move together)."""
    breadth = xkey == "edges_per_root"
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                         "legend.fontsize": 9, "figure.facecolor": "white"})
    colors = frozen["colors"]
    series = {}
    for arm in sorted(points):
        scored = [points[arm][end] for end in sorted(points[arm]) if "score" in points[arm][end]]
        if scored:
            series[arm] = scored
    groups = (("First screen, LR 3e-4", lambda b, r: not b.startswith("N") and r == "L3"),
              ("First screen, LR 1e-4", lambda b, r: not b.startswith("N") and r == "L1"),
              ("Second screen (LR 3e-4 unless named)", lambda b, r: b.startswith("N")))
    if breadth:
        figure, axes = plt.subplots(1, 3, figsize=(19, 7.2), sharey=True)
        figure.subplots_adjust(bottom=.15, wspace=.05)
    else:
        figure, grid = plt.subplots(2, 2, figsize=(16, 13), sharey=True)
        figure.subplots_adjust(bottom=.1, wspace=.05, hspace=.2)
        axes = grid.ravel()
    labels = []
    for axis, (title, member) in zip(axes, groups):
        for arm, scored in series.items():
            base, rate = arm.rsplit("_", 1)
            x = [p[xkey] for p in scored]
            y = [p["score"] for p in scored]
            if not member(base, rate):
                axis.plot(x, y, "-", color="#c9cfd8", linewidth=.9, zorder=1)
                continue
            color = colors[base]
            axis.errorbar(x, y, yerr=[[p["score"] - p["low"] for p in scored],
                                      [p["high"] - p["score"] for p in scored]],
                          fmt="o-", color=color, ecolor=color, elinewidth=.8, capsize=2,
                          markersize=4.5, linewidth=1.5, zorder=3)
            if breadth:
                axis.plot(x[0], y[0], "o", markersize=7, markerfacecolor="white", markeredgecolor=color, zorder=4)
                axis.plot(x[-1], y[-1], "D", markersize=6, color=color, zorder=4)
            labels.append(axis.annotate(SCHEDULES[base], (x[-1], y[-1]), xytext=(10, 0),
                                        textcoords="offset points", fontsize=7.5, color="#3a4656",
                                        va="center", zorder=4,
                                        arrowprops={"arrowstyle": "-", "color": "#8a95a5", "linewidth": .7,
                                                    "shrinkA": 0, "shrinkB": 4}))
        axis.set(xscale="log", yscale="log", title=title,
                 xlabel=("Own-claim edges / root (500-iteration window ending at the snapshot)" if breadth
                         else "Cumulative own-claim edges (≈ 200k × iterations)"))
        axis.grid(which="major", color="#dfe4eb", linewidth=.7)
        axis.set_axisbelow(True)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        if breadth:
            axis.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
            axis.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            axis.set_xlim(65, 1300)
        else:
            axis.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 4, 5)))
            axis.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e6:g}M"))
            axis.set_xlim(85e6, 700e6)
        axis.xaxis.set_minor_formatter(NullFormatter())
    if not breadth:
        plot_unit_weight_panel(axes[3], series, labels)
    for axis in (axes[:1] if breadth else axes[::2]):
        axis.set_ylabel("Depth-one CALL score (lower is better)")
    axes[0].yaxis.set_major_locator(LogLocator(base=10, subs=(1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8, 9)))
    axes[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
    axes[0].yaxis.set_minor_formatter(NullFormatter())
    place_labels(figure, labels)
    start = "Hollow circle: first snapshot (500 iterations); diamond: latest. " if breadth else ""
    middle = ("" if breadth else "Bottom right: Stage A (dashed) and overnight (solid) arms, with unit regret-record weights except Wsqrt-8 (√ weights), "
              "on actual sampled edges; grey there: every screen arm. A2 and A3 past 1B, W1-42 past 1.5B: Q refit every 500 iterations.\n")
    figure.text(.5, .02 if breadth else .015,
                start + "Each line joins one arm's O4 snapshots. Grey: all other screen arms. " + middle +
                "Bars: 95% Monte Carlo scoring intervals only. Colours follow the dashboard.",
                ha="center", fontsize=9, color="#536175")
    name = "natural_units_69_screens_breadth_trajectories.png" if breadth else "natural_units_69_screens_trajectories.png"
    figure.savefig(FIGURES / name, dpi=170, bbox_inches="tight")
    plt.close(figure)
    print(name)


def plot_unit_weight_panel(axis, series, labels):
    """Fourth panel: Stage A and the overnight arms, every screen arm in grey behind."""
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    unit = json.loads(UNIT_DATA.read_text(encoding="utf-8"))
    for scored in series.values():
        axis.plot([p["cumulative_edges"] for p in scored], [p["score"] for p in scored], "-",
                  color="#c9cfd8", linewidth=.9, zorder=1)
    for arm, (text, color) in UNIT_ARMS.items():
        if arm not in unit["arms"]:
            continue
        scored = unit_snapshots(unit, arm)
        x = [p["cumulative_edges"] for p in scored]
        y = [p["score"] for p in scored]
        stage_a = arm.startswith("W")
        bars = axis.errorbar(x, y, yerr=[[p["score"] - p["low"] for p in scored], [p["high"] - p["score"] for p in scored]],
                             fmt="o" + ("--" if stage_a else "-"), color=color, ecolor=color, elinewidth=.8,
                             capsize=2, markersize=4.5, linewidth=1.5, zorder=3,
                             markerfacecolor="white" if stage_a else color)
        label = axis.annotate(text, (x[-1], y[-1]), xytext=(10, 0), textcoords="offset points",
                              fontsize=7.5, color="#3a4656", va="center", zorder=4,
                              arrowprops={"arrowstyle": "-", "color": "#8a95a5", "linewidth": .7,
                                          "shrinkA": 0, "shrinkB": 4})
        if arm in UNIT_LABEL_OFFSETS:
            label.fixed = UNIT_LABEL_OFFSETS[arm]
        labels.append(label)
    fetched = unit["fetched_utc"][8:10].lstrip("0") + " Oct " + unit["fetched_utc"][11:16]
    axis.set(xscale="log", yscale="log", xlabel="Cumulative own-claim edges (actual sampled)",
             title=f"Unit and √ regret-record weights: Stage A and overnight arms (scores at {fetched} UTC)")
    axis.grid(which="major", color="#dfe4eb", linewidth=.7)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    axis.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 3, 5)))
    axis.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e9:g}B" if v >= 1e9 else f"{v / 1e6:g}M"))
    axis.xaxis.set_minor_formatter(NullFormatter())
    axis.set_xlim(70e6, 1e10)
    axis.set_ylim(bottom=0.122)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--url", default="http://127.0.0.1:18783/data.json?format=full")
    args = parser.parse_args()
    if args.fetch:
        fetch(args.url)
    frozen, points = load()
    plot(frozen, points)
    plot_trajectories(frozen, points)
    plot_trajectories(frozen, points, xkey="edges_per_root")


if __name__ == "__main__":
    main()
