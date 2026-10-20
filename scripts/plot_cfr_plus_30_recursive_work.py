"""Compare 30-claim depth-two scores by roots and logged claim-edge work."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FormatStrFormatter


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "artifacts/cfr_plus_30_5090_archive"
HISTORICAL = ARCHIVE / "extracted_policies/cfr30_5090_export_20261007"
EVALUATIONS = ARCHIVE / "evaluation/cfr_plus_30_incoming_evaluations/precise_evaluations/summary.json"
WORK = ROOT / "docs/data/cfr_plus_30_recursive_work_20261011.json"
OUTPUT = ROOT / "docs/figures/experiment_cfr_plus_30_recursive_work.png"


def historical_roots():
    scores = {
        row["id"]: row["discovered_exploitability"]
        for row in json.loads(EVALUATIONS.read_text())
    }
    series = []
    for run in (
        "cfr30_5090_inverse_rebalanced_20261006",
        "cfr30_5090_lr1e4_fork_0210_20261006",
    ):
        directory = HISTORICAL / run
        snapshots = [json.loads(line) for line in (directory / "snapshots.jsonl").open()]
        selected = {
            row["iteration"]: row for row in snapshots
            if f"{run}_{row['snapshot']}_average_policy" in scores
        }
        points = []
        with (directory / "training.jsonl").open() as training:
            for line in training:
                row = json.loads(line)
                snapshot = selected.get(row["iteration"])
                if snapshot is not None:
                    score = scores[f"{run}_{snapshot['snapshot']}_average_policy"]
                    points.append((sum(row["cumulative_roots"]), score))
        series.extend(points)
    return np.array(sorted(set(series)))


def main():
    work = json.loads(WORK.read_text())
    historical = historical_roots()
    figure, (roots_axis, edges_axis) = plt.subplots(1, 2, figsize=(13, 5.3))
    roots_axis.plot(historical[:, 0], historical[:, 1], "o-", color="#375a9e",
                    markersize=3, label="Historical full expansion (5090)")
    for arm, color, label in (
        ("risk", "#bf7417", "Recursive Q + risk selector"),
        ("control", "#2c8c61", "Same-checkpoint risk control"),
        ("decision", "#a64258", "Decision-aware selector"),
    ):
        rows = np.array(work[arm])
        roots_axis.plot(rows[:, 1], rows[:, 4], "o-", color=color,
                        markersize=3, label=label)
        edges_axis.plot(rows[:, 2], rows[:, 4], "o-", color=color,
                        markersize=3, label=label)
    edges_axis.plot(historical[:, 0] * 157, historical[:, 1], "o--",
                    color="#375a9e", markersize=3,
                    label="Historical full (estimated: 157 edges/root)")
    risk = np.array(work["risk"])
    edges_axis.plot(risk[:, 3], risk[:, 4], ":", color="#bf7417", alpha=0.6,
                    label="Risk trajectory at counterfactual full-edge count")
    roots_axis.set(xlabel="Cumulative traverser roots, both seats",
                   ylabel="Depth-2 discovered exploitability",
                   title="Quality per root (not equal work)")
    edges_axis.set(xlabel="Cumulative traverser claim edges (full run estimated)",
                   ylabel="Depth-2 discovered exploitability",
                   title="Quality versus claim-edge work")
    for axis in (roots_axis, edges_axis):
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_ylim(0.011, 0.038)
        axis.yaxis.set_major_locator(FixedLocator([0.012, 0.015, 0.018, 0.02, 0.025, 0.03, 0.035]))
        axis.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        axis.yaxis.set_minor_locator(FixedLocator([]))
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    figure.suptitle("30 claims: full expansion versus capped recursive-Q family")
    figure.text(0.5, 0.005,
                "Blue dashed edge positions are rough estimates, not logged work; full expansion can generate extra descendants. "
                "Orange dotted curve is a cost counterfactual, not another trained policy.",
                ha="center", fontsize=8)
    figure.tight_layout(rect=(0, 0.05, 1, 0.95))
    figure.savefig(OUTPUT, dpi=170)
    plt.close(figure)


if __name__ == "__main__":
    main()
