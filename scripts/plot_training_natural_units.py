from __future__ import annotations

import argparse
import bisect
import csv
import gzip
import json
import math
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/data"
FIGURES = ROOT / "docs/figures"
COLORS = {"C": "#0072b2", "P": "#9b59b6", "O_inverse": "#d55e00",
          "O_inverse_P": "#009e73", "L1": "#444444", "L3": "#b18a00",
          "L10": "#cc79a7", "E42": "#0072b2", "E82": "#d55e00",
          "E43": "#009e73", "E20": "#9b59b6"}


def json_rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def collect69(parent):
    collected = {}
    for arm in ("L1", "L3", "L10", "E42", "E82", "E43", "E20"):
        directory = parent / ("cfr69_lr_screen_20261013" if arm.startswith("L")
                              else "cfr69_edge_allocation_20261014") / arm
        snapshots = {path.parent.name: json.loads(path.read_text())
                     for path in (directory / "snapshots").glob("*/READY.json")}
        wanted = {row["iteration"] for row in snapshots.values()}
        work = {}
        for row in json_rows(directory / "training.jsonl"):
            if row["iteration"] in wanted:
                fields = ("iteration", "cumulative_roots", "cumulative_sampled_claim_edges",
                          "measured_training_min", "roots_by_player", "edge_controller")
                work[row["iteration"]] = {key: row.get(key) for key in fields}
        collected[arm] = []
        for snapshot, metadata in sorted(snapshots.items()):
            iteration = metadata["iteration"]
            if iteration not in work:
                raise ValueError(f"No exact logged work for {arm}/{snapshot}")
            collected[arm].append({"snapshot": snapshot, **work[iteration]})
    return collected


def collect69_iterations(parent, output):
    count = 0
    with gzip.open(output, "wt", encoding="utf-8") as destination:
        for arm in ("prefix", "L1", "L3", "L10", "E42", "E82", "E43", "E20"):
            directory = parent / ("cfr69_lr_screen_20261013" if arm == "prefix" or arm.startswith("L")
                                  else "cfr69_edge_allocation_20261014") / arm
            with (directory / "training.jsonl").open() as source:
                for line in source:
                    if not line.endswith("\n"):
                        continue
                    row = json.loads(line)
                    extracted = {key: row.get(key) for key in (
                        "iteration", "measured_training_min", "roots_by_player", "timing", "q_ready",
                        "iteration_s", "sampled_claim_edges_by_player",
                    )}
                    extracted.update(arm=arm, sampled_claim_edges=row["action_sampling"]["sampled_claim_edges"])
                    destination.write(json.dumps(extracted) + "\n")
                    count += 1
    print(f"Exported {count} completed per-iteration records")


def iteration_units(row):
    roots = sum(row["roots_by_player"])
    if roots <= 0 or row["sampled_claim_edges"] <= 0:
        raise ValueError("Per-iteration roots and edges must be positive")
    timing = row["timing"]
    fit = timing["regret_training_s"] + timing["strategy_training_s"]
    return {**row, "roots_total": roots,
            "edges_per_root": row["sampled_claim_edges"] / roots,
            "traversal_to_fitting": timing["traversal_s"] / fit if fit > 0 else None}


def window_units(points):
    previous = {"iteration": 0, "roots": 0, "edges": 0}
    result = []
    for point in sorted(points, key=lambda row: row["iteration"]):
        row = dict(point)
        iterations = row["iteration"] - previous["iteration"]
        roots = row["roots"] - previous["roots"]
        edges = row.get("edges")
        if iterations <= 0 or roots <= 0:
            raise ValueError("Window work must increase monotonically")
        row["window_roots_per_iteration"] = roots / iterations
        if edges is not None:
            difference = edges - previous["edges"]
            if difference <= 0:
                raise ValueError("Claim-edge work must increase monotonically")
            row["window_edges_per_iteration"] = difference / iterations
            row["window_edges_per_root"] = difference / roots
        result.append(row)
        previous = row
    return result


def interpolate_work(work, iteration):
    iterations = [row["iteration"] for row in work]
    index = bisect.bisect_left(iterations, iteration)
    if index < len(work) and iterations[index] == iteration:
        return work[index], "logged"
    if index == 0 or index == len(work):
        raise ValueError("Refusing to extrapolate work beyond saved logs")
    lower, upper = work[index - 1], work[index]
    fraction = (iteration - lower["iteration"]) / (upper["iteration"] - lower["iteration"])
    return {key: lower[key] + fraction * (upper[key] - lower[key])
            for key in ("roots", "edges")}, "linear interpolation of cumulative counters"


def neural18():
    folders = {
        "C": "cfr_plus_18_neural_recipe_ablations_20261005/C",
        "P": "cfr_plus_18_neural_recipe_ablations_20261005/P",
        "O_inverse": "cfr_plus_18_regret_schedules_20261005/O_inverse",
        "O_inverse_P": "cfr_plus_18_combined_recipe_20261006/O_inverse_P",
    }
    series = {}
    for arm, folder in folders.items():
        directory = DATA / folder
        work = [{"iteration": row["iteration"], "roots": sum(row["cumulative_roots"]),
                 "edges": row["cumulative_claim_edges"]}
                for row in json_rows(directory / "training_work_thinned.jsonl")]
        points = []
        for evaluation in json_rows(directory / "evaluations_o4.jsonl"):
            iteration = evaluation["iteration"]
            if iteration > work[-1]["iteration"] or evaluation["exploitability"] <= 0:
                continue
            counts, source = interpolate_work(work, iteration)
            points.append({"iteration": iteration, "roots": counts["roots"],
                           "edges": counts["edges"], "score": evaluation["exploitability"],
                           "work_source": source, "evaluator": "exact", "arm": arm})
        series[arm] = window_units(points)
    return series


def tabular18():
    series = {}
    for arm in ("k256", "k1024", "k4096", "k16384", "ramp_up", "ramp_down"):
        directory = DATA / "cfr_plus_18_root_schedules_20261002" / arm
        if not directory.exists():
            continue
        points = [{"iteration": row["iteration"], "roots": 2 * row["cumulative_roots_per_player"],
                   "score": row["exploitability"], "evaluator": "exact", "arm": arm,
                   "work_source": "logged root counters; no claim-edge counters"}
                  for row in json_rows(directory / "evaluations.jsonl")
                  if row["exploitability"] > 0]
        series[arm] = window_units(points)
    return series


def joined69(work, dashboard):
    matches = {(row["arm"], row["snapshot"]): row for row in dashboard["matches"]}
    series = {}
    for arm, points in work.items():
        normalized = []
        for point in points:
            match = matches.get((arm, point["snapshot"]), {})
            estimate = match.get("depth1_call") or {}
            if not estimate or estimate["iteration"] != point["iteration"]:
                continue
            normalized.append({"arm": arm, "snapshot": point["snapshot"],
                               "iteration": point["iteration"], "roots": sum(point["cumulative_roots"]),
                               "edges": point["cumulative_sampled_claim_edges"],
                               "score": estimate["exploitability_estimate"],
                               "low": estimate["low"], "high": estimate["high"],
                               "evaluator": "depth1_call", "work_source": "exact logged cumulative counters"})
        if normalized:
            series[arm] = window_units(normalized)
    return series


def plot_all(work69, dashboard):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                         "legend.fontsize": 9, "figure.facecolor": "white"})
    FIGURES.mkdir(exist_ok=True)
    all_rows = []

    def setup(axis, title, xlabel, ylabel):
        axis.set(xscale="log", yscale="log", title=title, xlabel=xlabel, ylabel=ylabel)
        axis.grid(which="major", color="#dfe4eb", linewidth=.7)
        axis.grid(which="minor", color="#eef1f5", linewidth=.4)
        axis.set_axisbelow(True)
        axis.tick_params(axis="x", labelrotation=25, labelsize=9)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        for scale, limits in ((axis.xaxis, axis.get_xlim()), (axis.yaxis, axis.get_ylim())):
            if limits[1] / limits[0] < 2:
                power = 10 ** math.floor(math.log10((limits[1] - limits[0]) / 4))
                step = next(value * power for value in (1, 2, 2.5, 5, 10)
                            if value * power >= (limits[1] - limits[0]) / 4)
                ticks = [index * step for index in range(math.ceil(limits[0] / step),
                                                         math.floor(limits[1] / step) + 1)]
                scale.set_major_locator(FixedLocator(ticks))
            else:
                scale.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
            def label(value, position):
                for factor, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
                    if value >= factor:
                        return f"{value / factor:g}{suffix}"
                return f"{value:g}"
            scale.set_major_formatter(FuncFormatter(label))
            scale.set_minor_locator(LogLocator(base=10, subs=(3, 4, 6, 7, 8, 9)))
            scale.set_minor_formatter(NullFormatter())

    def line(axis, points, xkey, ykey, arm, color, intervals=False):
        selected = [row for row in points if isinstance(row.get(xkey), (int, float))
                    and isinstance(row.get(ykey), (int, float)) and row[xkey] > 0 and row[ykey] > 0]
        axis.plot([row[xkey] for row in selected], [row[ykey] for row in selected],
                  "o-", color=color, label=arm, markersize=3, linewidth=1.4)
        if intervals:
            axis.errorbar([row[xkey] for row in selected], [row[ykey] for row in selected],
                          yerr=[[max(0, row[ykey] - max(1e-6, row["low"])) for row in selected],
                                [max(0, row["high"] - row[ykey]) for row in selected]],
                          fmt="none", ecolor=color, linewidth=.8, capsize=2, alpha=.7)

    def save(figure, name, caption):
        figure.text(.5, .015, caption, ha="center", fontsize=9, color="#536175")
        figure.savefig(FIGURES / name, dpi=170, bbox_inches="tight")
        plt.close(figure)
        print(name)

    series = neural18()
    figure, axes = plt.subplots(1, 3, figsize=(16, 5))
    figure.subplots_adjust(bottom=.23, wspace=.34)
    for arm, points in series.items():
        for axis, xkey, ykey in zip(axes, ("iteration", "iteration", "edges"),
                                   ("window_edges_per_iteration", "window_edges_per_root", "score")):
            line(axis, points, xkey, ykey, arm, COLORS[arm])
        all_rows.extend({"game": 18, "family": "neural", **row} for row in points)
    setup(axes[0], "Data collected before each update", "CFR+ iteration", "Window mean own edges / iteration")
    setup(axes[1], "Realized tree breadth", "CFR+ iteration", "Window mean own edges / root")
    setup(axes[2], "Quality at equal traversal work", "Cumulative own-claim edges", "Exact exploitability (O4)")
    axes[2].legend(frameon=False)
    save(figure, "natural_units_18_neural.png", "Window means between evaluation snapshots; interpolated only inside saved counter ranges. Both players combined.")

    series = tabular18()
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    figure.subplots_adjust(bottom=.22, wspace=.3)
    palette = ["#0072b2", "#d55e00", "#009e73", "#9b59b6", "#444444", "#cc79a7"]
    for (arm, points), color in zip(series.items(), palette):
        line(axes[0], points, "roots", "score", arm, color)
        line(axes[1], points, "iteration", "window_roots_per_iteration", arm, color)
        all_rows.extend({"game": 18, "family": "tabular", **row} for row in points)
    setup(axes[0], "Does batching change quality per sampled deal?", "Cumulative roots, both players", "Exact exploitability")
    setup(axes[1], "Data per update: observed schedules", "CFR+ iteration", "Window mean roots / iteration, both players")
    axes[0].legend(frameon=False, ncol=2)
    save(figure, "natural_units_18_root_allocation.png", "Tabular regrets and exact averages; full own expansion. Claim-edge counts unavailable: no invented edge conversion.")

    series = joined69(work69, dashboard)
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    figure.subplots_adjust(bottom=.22, wspace=.3)
    for arm, points in series.items():
        line(axes[0], points, "edges", "score", arm, COLORS[arm], intervals=True)
        line(axes[1], points, "iteration", "score", arm, COLORS[arm], intervals=True)
        all_rows.extend({"game": 69, "family": "neural", **row} for row in points)
    setup(axes[0], "Quality per expanded own claim", "Cumulative own-claim edges", "Depth-one CALL discovered exploitability")
    setup(axes[1], "Quality per policy-update cycle", "CFR+ iteration", "Depth-one CALL discovered exploitability")
    axes[0].legend(frameon=False, ncol=2)
    save(figure, "natural_units_69_quality.png", "95% Monte Carlo intervals, not BR approximation error. L includes its shared prefix; E starts from scratch.")

    for ykey, filename, title, ylabel in (
        ("window_edges_per_iteration", "natural_units_69_allocation.png",
         "69 claims: where each recipe spends its edges", "Window mean own-claim edges / iteration"),
        ("window_roots_per_iteration", "natural_units_69_roots_allocation.png",
         "69 claims: sampled deals versus realized tree breadth", "Window mean roots / iteration, both players"),
    ):
        figure, axis = plt.subplots(figsize=(9, 6))
        figure.subplots_adjust(bottom=.18, right=.8)
        for arm, points in series.items():
            line(axis, points, "window_edges_per_root", ykey, arm, COLORS[arm])
            first, last = points[0], points[-1]
            axis.plot(first["window_edges_per_root"], first[ykey], "o",
                      markerfacecolor="white", markeredgecolor=COLORS[arm], markersize=7)
            axis.plot(last["window_edges_per_root"], last[ykey], "D",
                      color=COLORS[arm], markersize=5)
            offsets = {"E42": (22, -18), "E82": (40, -38), "E43": (18, -60),
                       "L1": (12, -5), "L3": (12, 15), "L10": (12, -5), "E20": (12, 10)}
            axis.annotate(f"{arm} {last['snapshot']}", (last["window_edges_per_root"], last[ykey]),
                          xytext=offsets[arm], textcoords="offset points", fontsize=8, color=COLORS[arm],
                          arrowprops={"arrowstyle": "-", "color": COLORS[arm], "linewidth": .6})
        setup(axis, title, "Window mean own-claim edges / root", ylabel)
        limits = axis.get_xlim(), axis.get_ylim()
        if ykey == "window_roots_per_iteration":
            for edges in (1e6, 6e6, 1e7):
                axis.plot(limits[0], [edges / value for value in limits[0]], "--", color="#a9b1bc", linewidth=.8)
            caption = "Hollow circles: first; diamonds: latest. Dashed diagonals: 1M, 6M, 10M edges/update (bottom to top)."
        else:
            for roots in (1000, 10000, 100000):
                axis.plot(limits[0], [value * roots for value in limits[0]], "--", color="#a9b1bc", linewidth=.8)
            caption = "Hollow circles: first snapshot; diamonds: latest. Dashed diagonals: 1k, 10k, 100k roots/update (bottom to top)."
        axis.set_xlim(limits[0])
        axis.set_ylim(limits[1])
        axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
        save(figure, filename, caption)

    work30 = json.loads((DATA / "cfr_plus_30_recursive_work_20261011.json").read_text())
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    figure.subplots_adjust(bottom=.22, wspace=.3)
    for arm, color in (("risk", "#d55e00"), ("control", "#009e73"), ("decision", "#9b59b6")):
        previous_roots = previous_edges = None
        points = []
        for minute, roots, edges, available, score in work30[arm]:
            row = {"arm": arm, "roots": roots, "edges": edges, "score": score,
                   "window_edges_per_root": ((edges - previous_edges) / (roots - previous_roots)
                                             if previous_roots is not None else None),
                   "training_min": minute, "evaluator": "depth2_call",
                   "work_source": "logged work; edge prefix before iteration 838 omitted"}
            points.append(row)
            previous_roots, previous_edges = roots, edges
        line(axes[0], points, "edges", "score", arm, color)
        line(axes[1], points, "roots", "window_edges_per_root", arm, color)
        all_rows.extend({"game": 30, "family": "recursive_q", **row} for row in points)
    setup(axes[0], "Quality versus measured expansion work", "Cumulative own-claim edges", "Depth-two discovered exploitability")
    setup(axes[1], "Actual breadth of later sampled roots", "Cumulative roots, both players", "Window mean own-claim edges / root")
    axes[0].legend(frameon=False)
    save(figure, "natural_units_30_recursive.png", "No estimated full-run edges. Breadth uses snapshot-to-snapshot differences; each series' first interval is omitted.")

    iteration_path = DATA / "natural_units_69_iterations_20261014.jsonl.gz"
    if iteration_path.exists():
        from collections import defaultdict
        import numpy as np
        from scipy.ndimage import median_filter

        per_arm = defaultdict(dict)
        with gzip.open(iteration_path, "rt", encoding="utf-8") as stream:
            for raw in stream:
                row = iteration_units(json.loads(raw))
                per_arm[row["arm"]][row["iteration"]] = row
        ordered = {arm: sorted(rows.values(), key=lambda row: row["iteration"])
                   for arm, rows in per_arm.items()}
        for arm, rows in ordered.items():
            recent = [row for row in rows if row["iteration"] > 100][-100:]
            if recent:
                print(f"{arm}: latest-100 median roots={np.median([row['roots_total'] for row in recent]):.0f}, "
                      f"edges/root={np.median([row['edges_per_root'] for row in recent]):.1f}, "
                      f"traversal/fit={np.median([row['traversal_to_fitting'] for row in recent]):.2f}")
        figure, axes = plt.subplots(1, 3, figsize=(16, 5))
        figure.subplots_adjust(bottom=.24, wspace=.32)
        for arm, rows in ordered.items():
            color = COLORS.get(arm, "#a4aab3")
            iterations = [row["iteration"] for row in rows]
            for axis, values in zip(axes, (
                [row["roots_total"] for row in rows],
                [row["roots_by_player"][0] for row in rows],
                [row["roots_by_player"][1] for row in rows],
            )):
                axis.step(iterations, values, where="post", color=color, label=arm, linewidth=1.4)
        for axis, title, ylabel in zip(axes, ("Both players", "Player 1 traversals", "Player 2 traversals"),
                                      ("Actual roots / iteration", "Actual player-1 roots / iteration", "Actual player-2 roots / iteration")):
            setup(axis, title, "CFR+ iteration", ylabel)
            axis.axvspan(1, 100, color="#d9dfe8", alpha=.3, zorder=0)
            axis.axvline(100, color="#9aa5b4", linestyle=":", linewidth=1)
        axes[0].legend(frameon=False, fontsize=8, ncol=2)
        save(figure, "natural_units_69_roots_each_iteration.png", "Every completed iteration, unsmoothed. Gray region: first 100 iterations, not a certified settling threshold. Prefix is shared by L arms.")

        figure, axes = plt.subplots(1, 3, figsize=(16, 5))
        figure.subplots_adjust(bottom=.24, wspace=.32)
        for arm, rows in ordered.items():
            color = COLORS.get(arm, "#a4aab3")
            for axis, key in zip(axes, ("sampled_claim_edges", "edges_per_root", "traversal_to_fitting")):
                valid = [row for row in rows if row.get(key) is not None and row[key] > 0]
                iterations = [row["iteration"] for row in valid]
                values = np.array([row[key] for row in valid])
                axis.plot(iterations, values, color=color, alpha=.12, linewidth=.5)
                smoothed = median_filter(values, size=51, mode="nearest")
                axis.plot(iterations, smoothed, color=color, label=arm, linewidth=1.4)
        for axis, title, ylabel in zip(axes,
            ("Achieved data per update", "Realized tree size", "What dominates each iteration?"),
            ("Own-claim edges / iteration", "Own-claim edges / root", "Traversal seconds / online fitting seconds")):
            setup(axis, title, "CFR+ iteration", ylabel)
            axis.axvspan(1, 100, color="#d9dfe8", alpha=.3, zorder=0)
            axis.axvline(100, color="#9aa5b4", linestyle=":", linewidth=1)
        axes[2].axhline(1, color="#596577", linestyle="--", linewidth=1)
        axes[0].legend(frameon=False, fontsize=8, ncol=2)
        save(figure, "natural_units_69_iteration_work_and_cost.png", "Faint: individual iterations; solid: centered 51-iteration median. Cost ratio excludes Q fits, O4, serialization and evaluation.")

    fields = sorted({key for row in all_rows for key in row})
    with (DATA / "training_natural_units_20261014.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"Exported {len(all_rows)} derived observations")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect69", type=Path)
    parser.add_argument("--collect69-iterations", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dashboard-url")
    args = parser.parse_args()
    if args.collect69:
        args.output.write_text(json.dumps(collect69(args.collect69), indent=2) + "\n")
        return
    if args.collect69_iterations:
        collect69_iterations(args.collect69_iterations, args.output)
        return
    dashboard_path = DATA / "natural_units_69_dashboard_20261014.json"
    if args.dashboard_url:
        with urlopen(args.dashboard_url, timeout=20) as response:
            dashboard = json.load(response)
        dashboard_path.write_text(json.dumps(dashboard, indent=2) + "\n")
    else:
        dashboard = json.loads(dashboard_path.read_text())
    work = json.loads((DATA / "natural_units_69_work_20261014.json").read_text())
    plot_all(work, dashboard)


if __name__ == "__main__":
    main()
