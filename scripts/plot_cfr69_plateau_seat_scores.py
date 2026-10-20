"""Plot the two seat components of the 69-claim depth-one CALL score.

Export the small summary on the evaluator VM, then plot it locally.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ARMS = ("A2_L3_FORK", "D", "D2M", "D4M", "D8M")
COLORS = {
    "A2_L3_FORK": "#5c6773",
    "D": "#009e73",
    "D2M": "#8c56a1",
    "D4M": "#142d5c",
    "D8M": "#c77605",
}


def export(root: Path, output: Path) -> None:
    records = []
    for arm in ARMS:
        for summary_path in sorted((root / "depth1_call" / arm).glob("*/summary.json")):
            ready_path = root / "incoming" / arm / summary_path.parent.name / "READY.json"
            if not ready_path.exists():
                continue
            try:
                score = json.loads(summary_path.read_text(encoding="utf-8"))
                ready = json.loads(ready_path.read_text(encoding="utf-8"))
                first, second = float(score["p_first"]), float(score["p_second"])
                edges = int(ready["cumulative_sampled_claim_edges"])
            except (KeyError, ValueError, json.JSONDecodeError):
                continue
            records.append({
                "arm": arm,
                "snapshot": summary_path.parent.name,
                "iteration": int(score["iteration"]),
                "edges_billion": edges / 1e9,
                "p_first": first,
                "p_second": second,
                "discovered_score": first + second - 1,
                "games_per_seat": int(score["games_per_seat"]),
                "combined_low": score.get("low"),
                "combined_high": score.get("high"),
                "updated_utc": score.get("updated_utc"),
            })
    records.sort(key=lambda record: (record["arm"], record["edges_billion"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "source": str(root),
        "method": "depth1_call_posterior_scoring_v1",
        "note": "Seat values are responder win probabilities, not position-specific exploitabilities.",
        "records": records,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(records)} snapshots to {output}")


def plot(source: Path, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = json.loads(source.read_text(encoding="utf-8"))["records"]
    figure, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, layout="constrained")
    panels = (
        (axes[0, 0], "p_first", "Responder starts", "Responder win probability"),
        (axes[0, 1], "p_second", "Responder moves second", "Responder win probability"),
        (axes[1, 0], "seat_difference", "First minus second", "Difference in win probability"),
        (axes[1, 1], "discovered_score", "Combined depth-one CALL score", "p_first + p_second − 1"),
    )
    for arm in ARMS:
        rows = [record for record in records if record["arm"] == arm]
        if not rows:
            continue
        x_values = [record["edges_billion"] for record in rows]
        for axis, field, _, _ in panels:
            values = ([record["p_first"] - record["p_second"] for record in rows]
                      if field == "seat_difference" else [record[field] for record in rows])
            axis.plot(x_values, values, color=COLORS[arm], linewidth=1.8,
                      marker="o", markersize=2.5, label=arm.replace("_FORK", ""))
    for axis, _, title, ylabel in panels:
        axis.set_title(title)
        axis.set_ylabel(ylabel)
        axis.grid(color="#e2e6ec", linewidth=.7)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    for axis in axes[1]:
        axis.set_xlabel("Cumulative sampled own-claim edges (billions)")
    axes[0, 0].legend(loc="best", fontsize=8, frameon=False)
    figure.suptitle("69 claims · depth-one CALL responder by seat", fontsize=14)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=170, bbox_inches="tight")
    plt.close(figure)
    print(f"Wrote {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    exporter = subcommands.add_parser("export")
    exporter.add_argument("--root", type=Path, required=True)
    exporter.add_argument("--output", type=Path, required=True)
    plotter = subcommands.add_parser("plot")
    plotter.add_argument("--input", type=Path,
                         default=ROOT / "docs/data/cfr69_plateau_seat_scores_20261017.json")
    plotter.add_argument("--output", type=Path,
                         default=ROOT / "docs/figures/cfr69_plateau_seat_scores.png")
    arguments = parser.parse_args()
    if arguments.command == "export":
        export(arguments.root, arguments.output)
    else:
        plot(arguments.input, arguments.output)


if __name__ == "__main__":
    main()
