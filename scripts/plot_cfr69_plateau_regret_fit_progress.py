"""Summarize and plot regret fitting in the 69-claim plateau forks.

Run ``extract`` on the trainer VM and copy only the small JSON output home.
Run ``plot`` locally to regenerate the figure from that JSON.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path


ARMS = ("D2M", "D4M", "D8M")
LINEAGE = {
    "A2_L10": ("cfr69_unit_weight_overnight_20261015/A2_L10", 1, 20000),
    "A2_L3_FORK": ("cfr69_unit_weight_overnight_20261015/A2_L3_FORK", 20001, 30000),
    "D": ("cfr69_plateau_forks_20261016/D", 30001, 33000),
    "D2M": ("cfr69_plateau_forks_20261016/D2M", 33001, 36500),
    "D4M": ("cfr69_plateau_forks_20261016/D4M", 36501, 38500),
    "D8M": ("cfr69_plateau_forks_20261016/D8M", 38501, None),
}
OVERLAP = {arm: (path, first, None) for arm, (path, first, _) in LINEAGE.items()}
BIN_EDGES = 250_000_000
ROOT = Path(__file__).resolve().parents[1]


def median(values: list[float]) -> float:
    return float(statistics.median(values))


def extract(runs_root: Path, output: Path, *, lineage: bool = False,
            overlap: bool = False) -> None:
    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    sources = (OVERLAP if overlap else LINEAGE if lineage
               else {arm: (arm, 1, None) for arm in ARMS})
    for arm, (relative_path, first_iteration, last_iteration) in sources.items():
        with (runs_root / relative_path / "training.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                iteration = record.get("iteration", 0)
                if iteration < first_iteration or (last_iteration is not None and iteration > last_iteration):
                    continue
                metrics = record.get("regret_fit_metrics")
                edges = record.get("cumulative_sampled_claim_edges")
                if not metrics or any(item is None for item in metrics) or edges is None:
                    continue
                grouped[(arm, int(edges) // BIN_EDGES)].append(record)

    bins = []
    for (arm, index), records in sorted(grouped.items()):
        players = []
        for player in range(2):
            metrics = [record["regret_fit_metrics"][player] for record in records]
            ratios = [item["e"] / item["n"] for item in metrics if item["n"] > 0]
            players.append({
                "n": median([item["n"] for item in metrics]),
                "m": median([item["m"] for item in metrics]),
                "e": median([item["e"] for item in metrics]),
                "residual_ratio": median(ratios) if ratios else None,
                "loss": median([record["regret_loss"][player] for record in records]),
                "records": median([record["regret_records"][player] for record in records]),
                "infosets": median([item["visited_infosets"] for item in metrics]),
            })
        bins.append({
            "arm": arm,
            "edges_billion": median([
                record["cumulative_sampled_claim_edges"] / 1e9 for record in records
            ]),
            "first_iteration": min(record["iteration"] for record in records),
            "last_iteration": max(record["iteration"] for record in records),
            "count": len(records),
            "players": players,
        })

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "source": str(runs_root),
        "lineage": lineage,
        "overlap": overlap,
        "segments": {arm: {"path": path, "first_iteration": first, "last_iteration": last}
                     for arm, (path, first, last) in sources.items()},
        "bin_width_edges": BIN_EDGES,
        "metrics": "n=old-to-target L1/target scale; m=movement L1/target scale; "
                   "e=new-to-target L1/target scale; residual_ratio=median(e/n)",
        "bins": bins,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(bins)} bins to {output}")


def rolling_median(values: list[float], width: int = 5) -> list[float]:
    radius = width // 2
    return [median(values[max(0, index - radius):index + radius + 1])
            for index in range(len(values))]


def plot(source: Path, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    data = json.loads(source.read_text(encoding="utf-8"))
    figure, axes = plt.subplots(3, 3, figsize=(16, 10), layout="constrained")
    colors = ("#0072b2", "#d55e00")
    labels = ("P1", "P2")

    for column, arm in enumerate(ARMS):
        rows = sorted((row for row in data["bins"] if row["arm"] == arm),
                      key=lambda row: row["edges_billion"])
        if not rows:
            continue
        x_values = [row["edges_billion"] for row in rows]
        for axis in axes[:, column]:
            axis.axvline(30, color="#666666", linestyle=":", linewidth=1)
            axis.grid(color="#e2e6ec", linewidth=.7)
            axis.set_axisbelow(True)
            axis.spines[["top", "right"]].set_visible(False)
            axis.set_xlim(min(x_values), max(x_values))
        axes[0, column].set_title(f"{arm} · {len(rows)} quarter-billion-edge bins")
        axes[0, column].axhline(1, color="#555555", linewidth=1)
        for player, color in enumerate(colors):
            ratio = [row["players"][player]["residual_ratio"] for row in rows]
            before = [100 * row["players"][player]["n"] for row in rows]
            after = [100 * row["players"][player]["e"] for row in rows]
            loss = [row["players"][player]["loss"] for row in rows]
            if all(value is not None and math.isfinite(value) for value in ratio):
                axes[0, column].scatter(x_values, ratio, s=7, color=color, alpha=.27)
                axes[0, column].plot(x_values, rolling_median(ratio), color=color, linewidth=2)
            axes[1, column].plot(x_values, rolling_median(before), color=color,
                                 linestyle="--", linewidth=1.7)
            axes[1, column].plot(x_values, rolling_median(after), color=color, linewidth=2)
            axes[2, column].scatter(x_values, loss, s=7, color=color, alpha=.25)
            axes[2, column].plot(x_values, rolling_median(loss), color=color, linewidth=2)
        axes[2, column].set_xlabel("Cumulative sampled own-claim edges (billions)")

    axes[0, 0].set_ylabel("Residual / initial gap\n1 = no net L1 reduction")
    axes[1, 0].set_ylabel("Gap / target magnitude (%)\ndashed = before, solid = after")
    axes[2, 0].set_ylabel("Regret minibatch MSE\n(raw target units)")
    figure.legend(handles=[Line2D([0], [0], color=color, linewidth=2, label=label)
                           for color, label in zip(colors, labels)],
                  loc="upper right", bbox_to_anchor=(.99, 1.035), ncol=2, frameon=False)
    figure.suptitle("69 claims · regret fitting through the D2M/D4M/D8M continuations", fontsize=15)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=170, bbox_inches="tight")
    plt.close(figure)
    print(f"Wrote {output}")


def plot_lineage(source: Path, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    data = json.loads(source.read_text(encoding="utf-8"))
    if not data.get("lineage"):
        raise ValueError("Expected an extract-lineage data file")
    figure, axes = plt.subplots(3, 1, figsize=(15, 10), sharex=True, layout="constrained")
    colors = ("#0072b2", "#d55e00")
    boundaries = []

    for index, arm in enumerate(LINEAGE):
        rows = sorted((row for row in data["bins"] if row["arm"] == arm),
                      key=lambda row: row["edges_billion"])
        if not rows:
            continue
        x_values = [row["edges_billion"] for row in rows]
        start = 0 if index == 0 else boundaries[-1]
        end = x_values[-1]
        if index + 1 < len(LINEAGE):
            next_arm = list(LINEAGE)[index + 1]
            next_rows = [row for row in data["bins"] if row["arm"] == next_arm]
            if next_rows:
                end = (end + min(row["edges_billion"] for row in next_rows)) / 2
        boundaries.append(end)
        if index % 2 == 0:
            for axis in axes:
                axis.axvspan(start, end, color="#e9edf2", alpha=.45, linewidth=0)
        axes[0].text((start + end) / 2, 1.035, arm.replace("_FORK", ""),
                     transform=axes[0].get_xaxis_transform(), ha="center", fontsize=9,
                     color="#455165")
        for player, color in enumerate(colors):
            ratio = [row["players"][player]["residual_ratio"] for row in rows]
            before = [100 * row["players"][player]["n"] for row in rows]
            after = [100 * row["players"][player]["e"] for row in rows]
            loss = [row["players"][player]["loss"] for row in rows]
            if all(value is not None and math.isfinite(value) for value in ratio):
                axes[0].plot(x_values, rolling_median(ratio), color=color, linewidth=1.8)
            axes[1].plot(x_values, rolling_median(before), color=color, linestyle="--", linewidth=1.5)
            axes[1].plot(x_values, rolling_median(after), color=color, linewidth=1.8)
            axes[2].plot(x_values, rolling_median(loss), color=color, linewidth=1.8)

    for axis in axes:
        for boundary in boundaries[:-1]:
            axis.axvline(boundary, color="#9ba4b0", linestyle=":", linewidth=.9)
        axis.grid(color="#e2e6ec", linewidth=.7)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_xlim(0, max(row["edges_billion"] for row in data["bins"]))
    axes[0].axhline(1, color="#555555", linewidth=1)
    axes[0].set_ylabel("Residual / initial gap\n1 = no net L1 reduction")
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Gap / target magnitude (%)\nlog scale; dashed = before")
    axes[2].set_ylabel("Regret minibatch MSE\n(raw target units)")
    axes[2].set_xlabel("Cumulative sampled own-claim edges (billions)")
    figure.legend(handles=[Line2D([0], [0], color=color, linewidth=2, label=label)
                           for color, label in zip(colors, ("P1", "P2"))],
                  loc="upper right", bbox_to_anchor=(.99, 1.025), ncol=2, frameon=False)
    figure.suptitle("69 claims · regret fitting from iteration one along the D8M ancestor chain", fontsize=15)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=170, bbox_inches="tight")
    plt.close(figure)
    print(f"Wrote {output}")


def plot_overlap(source: Path, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    data = json.loads(source.read_text(encoding="utf-8"))
    if not data.get("overlap"):
        raise ValueError("Expected an extract-overlap data file")
    colors = {
        "A2_L10": "#79838c",
        "A2_L3_FORK": "#343d46",
        "D": "#009e73",
        "D2M": "#8c56a1",
        "D4M": "#142d5c",
        "D8M": "#c77605",
    }
    figure, axes = plt.subplots(3, 2, figsize=(16, 10), sharex=True, layout="constrained")
    for column, player in enumerate(range(2)):
        axes[0, column].set_title(f"Player {player + 1}")
        axes[0, column].axhline(1, color="#555555", linewidth=1)
        for arm, color in colors.items():
            rows = sorted((row for row in data["bins"] if row["arm"] == arm),
                          key=lambda row: row["edges_billion"])
            if not rows:
                continue
            x_values = [row["edges_billion"] for row in rows]
            ratio = [row["players"][player]["residual_ratio"] for row in rows]
            before = [100 * row["players"][player]["n"] for row in rows]
            after = [100 * row["players"][player]["e"] for row in rows]
            loss = [row["players"][player]["loss"] for row in rows]
            if all(value is not None and math.isfinite(value) for value in ratio):
                axes[0, column].plot(x_values, rolling_median(ratio), color=color, linewidth=2)
            axes[1, column].plot(x_values, rolling_median(before), color=color,
                                 linestyle="--", linewidth=1.4)
            axes[1, column].plot(x_values, rolling_median(after), color=color, linewidth=2)
            axes[2, column].plot(x_values, rolling_median(loss), color=color, linewidth=2)
        for axis in axes[:, column]:
            axis.grid(color="#e2e6ec", linewidth=.7)
            axis.set_axisbelow(True)
            axis.spines[["top", "right"]].set_visible(False)
            axis.set_xlim(0, max(row["edges_billion"] for row in data["bins"]))
        axes[2, column].set_xlabel("Cumulative sampled own-claim edges (billions)")

    axes[0, 0].set_ylabel("Residual / initial gap\n1 = no net L1 reduction")
    axes[1, 0].set_yscale("log")
    axes[1, 1].set_yscale("log")
    axes[1, 0].set_ylabel("Gap / target magnitude (%)\nlog scale; dashed = before")
    axes[2, 0].set_ylabel("Regret minibatch MSE\n(raw target units)")
    figure.legend(handles=[Line2D([0], [0], color=color, linewidth=2,
                                  label=arm.replace("_FORK", ""))
                           for arm, color in colors.items()],
                  loc="upper center", bbox_to_anchor=(.5, 1.01), ncol=6, frameon=False)
    figure.suptitle("69 claims · full overlapping regret-fit histories", fontsize=15, y=1.045)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=170, bbox_inches="tight")
    plt.close(figure)
    print(f"Wrote {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    extractor = subcommands.add_parser("extract")
    extractor.add_argument("--runs-root", type=Path, required=True)
    extractor.add_argument("--output", type=Path, required=True)
    lineage_extractor = subcommands.add_parser("extract-lineage")
    lineage_extractor.add_argument("--runs-root", type=Path, required=True)
    lineage_extractor.add_argument("--output", type=Path, required=True)
    overlap_extractor = subcommands.add_parser("extract-overlap")
    overlap_extractor.add_argument("--runs-root", type=Path, required=True)
    overlap_extractor.add_argument("--output", type=Path, required=True)
    plotter = subcommands.add_parser("plot")
    plotter.add_argument("--input", type=Path, default=ROOT / "docs/data/cfr69_plateau_regret_fit_20261017.json")
    plotter.add_argument("--output", type=Path, default=ROOT / "docs/figures/cfr69_plateau_regret_fit_progress.png")
    lineage_plotter = subcommands.add_parser("plot-lineage")
    lineage_plotter.add_argument("--input", type=Path,
                                 default=ROOT / "docs/data/cfr69_full_lineage_regret_fit_20261017.json")
    lineage_plotter.add_argument("--output", type=Path,
                                 default=ROOT / "docs/figures/cfr69_full_lineage_regret_fit.png")
    overlap_plotter = subcommands.add_parser("plot-overlap")
    overlap_plotter.add_argument("--input", type=Path,
                                 default=ROOT / "docs/data/cfr69_overlapping_regret_fit_20261017.json")
    overlap_plotter.add_argument("--output", type=Path,
                                 default=ROOT / "docs/figures/cfr69_overlapping_regret_fit.png")
    arguments = parser.parse_args()
    if arguments.command == "extract":
        extract(arguments.runs_root, arguments.output)
    elif arguments.command == "extract-lineage":
        extract(arguments.runs_root, arguments.output, lineage=True)
    elif arguments.command == "extract-overlap":
        extract(arguments.runs_root, arguments.output, overlap=True)
    elif arguments.command == "plot-lineage":
        plot_lineage(arguments.input, arguments.output)
    elif arguments.command == "plot-overlap":
        plot_overlap(arguments.input, arguments.output)
    else:
        plot(arguments.input, arguments.output)


if __name__ == "__main__":
    main()
