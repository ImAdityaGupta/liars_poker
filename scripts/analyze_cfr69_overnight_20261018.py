from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ARMS = ("D8M", "D8M_W16", "D8M_L6", "D8M_F480")
WINDOWS = {
    "53_57B": list(range(42112, 42625, 128)),
    "58_62B": list(range(42752, 43265, 128)),
    "78_82B": list(range(45312, 45825, 128)),
}


def statistics(values):
    mean = float(np.mean(values))
    half = float(1.96 * np.std(values, ddof=1) / np.sqrt(len(values)))
    return {"mean": mean, "low": mean - half, "high": mean + half}


def evaluations(root, limit):
    summaries = {}
    for arm in ARMS:
        summaries[arm] = [json.loads(path.read_text())
                          for path in sorted((root / arm).glob("*/summary.json"))]
    files = {}
    for arm in ARMS:
        for name, iterations in WINDOWS.items():
            paths = [root / arm / f"{iteration:08d}i" for iteration in iterations]
            if all((path / "summary.json").exists() for path in paths):
                files[f"{arm}:{name}"] = paths
    count = min(limit, *(json.loads((path / "summary.json").read_text())["games_per_seat"]
                         for paths in files.values() for path in paths))
    cache = {}
    windows = {}
    arrays = {}
    for name, paths in files.items():
        scores = np.zeros((count, 2))
        for path in paths:
            if path not in cache:
                rows = np.empty((count, 2))
                with (path / "games.jsonl").open() as handle:
                    for index in range(count):
                        row = json.loads(next(handle))
                        if row["game"] != index or row["seed"] != 417:
                            raise ValueError(f"Unpaired game at {path}, {index}")
                        rows[index] = row["first"], row["second"]
                cache[path] = rows
            scores += cache[path] / len(paths)
        arrays[name] = scores
        windows[name] = {"iterations": [int(path.name[:-1]) for path in paths],
                         "games_per_seat": count, "score": statistics(scores.sum(axis=1) - 1),
                         "first": statistics(scores[:, 0]), "second": statistics(scores[:, 1])}
    comparisons = {}
    pairs = [("D8M_L6:78_82B", "D8M:78_82B"),
             ("D8M_W16:78_82B", "D8M:78_82B"),
             ("D8M:78_82B", "D8M:58_62B"),
             ("D8M_W16:78_82B", "D8M_W16:58_62B"),
             ("D8M:58_62B", "D8M:53_57B")]
    for first, second in pairs:
        difference = arrays[first] - arrays[second]
        comparisons[f"{first} minus {second}"] = {
            "score": statistics(difference.sum(axis=1)),
            "first": statistics(difference[:, 0]), "second": statistics(difference[:, 1])}
    return {"summaries": summaries, "windows": windows, "comparisons": comparisons,
            "paired_games_per_seat": count}


def training(root):
    result = {}
    for arm in ARMS:
        rows = {}
        with (root / arm / "training.jsonl").open() as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rows[row["iteration"]] = row
        ordered = [rows[iteration] for iteration in sorted(rows)]
        blocks = []
        for block_end in sorted({((row["iteration"] - 1) // 128 + 1) * 128 for row in ordered}):
            group = [row for row in ordered if block_end - 128 < row["iteration"] <= block_end]
            last = group[-1]
            def median(key):
                return np.median([row[key] for row in group], axis=0).tolist()
            metrics = [row["regret_fit_metrics"] for row in group]
            blocks.append({"iteration": last["iteration"], "count": len(group),
                           "edges": last.get("cumulative_sampled_claim_edges"),
                           "training_min": last["measured_training_min"],
                           "loss": median("regret_loss"), "records": median("regret_records"),
                           "buffer_sizes": median("regret_buffer_sizes"),
                           "roots": median("roots_by_player"), "lr": median("regret_learning_rates"),
                           "metrics": {key: np.median([[player[key] for player in pair]
                                                       for pair in metrics], axis=0).tolist()
                                       for key in ("n", "e", "m", "r", "visited_infosets")},
                           "timing": {key: float(np.median([row["timing"][key] for row in group]))
                                      for key in ("traversal_s", "regret_training_s", "strategy_training_s")}})
        result[arm] = {"blocks": blocks,
                       "snapshots": {str(iteration): {key: row.get(key) for key in
                                      ("cumulative_sampled_claim_edges", "measured_training_min")}
                                     for iteration, row in rows.items() if iteration % 128 == 0},
                       "latest": ordered[-1]}
    return result


def report(root, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    evaluated = json.loads((root / "docs/data/cfr69_overnight_evaluations_20261018.json").read_text())["data"]
    trained = json.loads((root / "docs/data/cfr69_overnight_training_20261018.json").read_text())["data"]
    colors = {"D8M": "#c77605", "D8M_W16": "#1565c0", "D8M_L6": "#009e73", "D8M_F480": "#9a7ab0"}
    labels = {"D8M": "D8M: reference", "D8M_W16": "W16: wider trees", "D8M_L6": "L6: twice the LR", "D8M_F480": "F480: four times the steps (stopped)"}
    figure, axes = plt.subplots(2, 2, figsize=(15, 10), layout="constrained")
    score_axis, difference_axis, error_axis, movement_axis = axes.flat
    for arm in ARMS:
        snapshots = trained[arm]["snapshots"]
        rows = [row for row in evaluated["summaries"][arm]
                if str(row["iteration"]) in snapshots and row["iteration"] >= 40576]
        edges = [snapshots[str(row["iteration"])]["cumulative_sampled_claim_edges"] / 1e9 for row in rows]
        scores = [row["exploitability_estimate"] for row in rows]
        score_axis.errorbar(edges, scores,
                            yerr=[[row["exploitability_estimate"] - row["low"] for row in rows],
                                  [row["high"] - row["exploitability_estimate"] for row in rows]],
                            fmt="x", color=colors[arm], alpha=.25, elinewidth=.6, markersize=3)
        if len(rows) >= 5:
            score_axis.plot(edges[2:-2], np.convolve(scores, np.ones(5) / 5, mode="valid"),
                            color=colors[arm], label=labels[arm], linewidth=2)
        blocks = [row for row in trained[arm]["blocks"] if row["iteration"] >= 40576]
        for player in range(2):
            style = "-" if player == 0 else "--"
            block_edges = [row["edges"] / 1e9 for row in blocks]
            error_axis.plot(block_edges, [row["metrics"]["e"][player] / row["metrics"]["n"][player]
                                         for row in blocks], style, color=colors[arm], alpha=.85)
            movement_axis.plot(block_edges, [row["metrics"]["r"][player] for row in blocks],
                               style, color=colors[arm], alpha=.85)
        late = [row for row in blocks if 45312 <= row["iteration"] <= 45824]
        if late:
            print(arm, json.dumps({key: np.median([row[key] for row in late], axis=0).tolist()
                                   for key in ("loss", "records", "roots")}))
            print("metrics", json.dumps({key: np.median([row["metrics"][key] for row in late], axis=0).tolist()
                                         for key in ("n", "e", "m", "r", "visited_infosets")}))
    score_axis.set(xscale="log", yscale="log", xlabel="Total sampled own-claim edges (billions; log scale)",
                   ylabel="Depth-one CALL discovered exploitability (log scale)",
                   title="No overnight breakthrough; higher LR moves upward", ylim=(.081, .097))
    score_axis.xaxis.set_major_locator(FixedLocator([40, 50, 60, 70, 80]))
    score_axis.yaxis.set_major_locator(FixedLocator([.082, .085, .09, .095]))
    for axis in (score_axis.xaxis, score_axis.yaxis):
        axis.set_major_formatter(FuncFormatter(lambda value, position: f"{value:g}"))
        axis.set_minor_locator(NullLocator())
    score_axis.axvline(65.185, color="#777777", linestyle=":", linewidth=1)
    score_axis.legend(fontsize=8, loc="upper right")
    score_axis.text(.02, .03, "Crosses: snapshots with marginal 95% intervals\nLines: centered five-snapshot means; not extra independent evidence",
                    transform=score_axis.transAxes, fontsize=8)
    comparisons = list(evaluated["comparisons"].items())[:4]
    short_labels = ["L6 minus D8M, late window", "W16 minus D8M, late window",
                    "D8M: late minus 58–62B", "W16: late minus 58–62B"]
    for position, ((name, result), label) in enumerate(zip(comparisons, short_labels)):
        score = result["score"]
        difference_axis.errorbar(score["mean"], position,
                                  xerr=[[score["mean"] - score["low"]], [score["high"] - score["mean"]]],
                                  fmt="o", color="#263238", capsize=4)
    difference_axis.set_yticks(range(len(comparisons)), short_labels, fontsize=9)
    difference_axis.invert_yaxis()
    difference_axis.axvline(0, color="#777777", linestyle=":")
    difference_axis.set(xlabel="Paired score difference: negative is better",
                        title=f"Whole-window comparisons ({evaluated['paired_games_per_seat']:,} paired games/seat)")
    for axis in (error_axis, movement_axis):
        axis.set_xlabel("Total sampled own-claim edges (billions)")
        axis.text(.02, .97, "Solid: P1 regret network   Dashed: P2", transform=axis.transAxes,
                  va="top", fontsize=9)
    error_axis.set(title="Post-fit error / intended change (L1 diagnostic)", ylabel="e / n", ylim=(.9, 1.4))
    error_axis.axhline(1, color="#777777", linestyle=":")
    movement_axis.set(title="How far the fit moves, relative to the intended change", ylabel="m / n", ylim=(.34, .72))
    for axis in axes.flat:
        axis.grid(alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(output, dpi=170)
    plt.close(figure)
    print(json.dumps(evaluated["windows"], indent=2))
    print(f"Wrote {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("training", "evaluations", "report"))
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--games", type=int, default=100000)
    args = parser.parse_args()
    if args.mode == "report":
        report(args.root, args.output)
        return
    data = training(args.root) if args.mode == "training" else evaluations(args.root, args.games)
    args.output.write_text(json.dumps({"captured_utc": datetime.now(timezone.utc).isoformat(),
                                      "data": data}, indent=2))
    print(f"Wrote {args.output}: {args.output.stat().st_size:,} bytes")
    if args.mode == "evaluations":
        print(json.dumps(data["comparisons"], indent=2))


if __name__ == "__main__":
    main()
