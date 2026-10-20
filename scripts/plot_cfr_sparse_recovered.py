"""Plot recovered 13 October sparse-expansion experiments."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
FIGURES = ROOT / "docs" / "figures"
COLORS = {"sparse_uniform": "#2563eb", "sparse_guided": "#ea580c"}


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def style(axis: plt.Axes) -> None:
    axis.grid(True, which="both", color="#e5e7eb", linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)


def plot_30_claim() -> None:
    run = ARTIFACTS / "cfr30_sparse_selector_20261013"
    evaluations = json.loads((run / "precise_evaluations" / "summary.json").read_text())
    comparisons = json.loads((run / "precise_evaluations" / "paired.json").read_text())
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")

    for arm, label in (("sparse_uniform", "Uniform"), ("sparse_guided", "Risk guided")):
        rows = read_jsonl(run / arm / "training.jsonl")
        roots_by_iteration = {
            row["iteration"]: sum(row["cumulative_roots"]) / 1e6 for row in rows
        }
        selected = sorted(
            (row for row in evaluations if row["arm"] == arm),
            key=lambda row: row["snapshot"],
        )
        minutes = [int(row["snapshot"][:-1]) for row in selected]
        roots = [
            roots_by_iteration[json.loads(
                (run / arm / "snapshots" / row["snapshot"] / "READY.json").read_text()
            )["iteration"]]
            for row in selected
        ]
        scores = [row["discovered_exploitability"] for row in selected]
        intervals = [row["half_width_95"] for row in selected]
        for axis, x_values in zip(axes[:2], (minutes, roots)):
            axis.errorbar(
                x_values, scores, yerr=intervals, label=label, color=COLORS[arm],
                marker="o", markersize=5, linewidth=1.8, capsize=3,
            )

    selected_pairs = sorted(comparisons, key=lambda row: row["left"])
    minutes = [int(row["left"].split("_")[-2][:-1]) for row in selected_pairs]
    axes[2].errorbar(
        minutes,
        [row["difference_left_minus_right"] for row in selected_pairs],
        yerr=[row["half_width_95"] for row in selected_pairs],
        color="#7c3aed", marker="o", linewidth=1.8, capsize=3,
    )
    axes[2].axhline(0, color="#374151", linestyle="--", linewidth=1)

    for axis in axes:
        style(axis)
    for axis in axes[:2]:
        axis.set_yscale("log")
        axis.set_ylabel("Depth-2 discovered exploitability")
    axes[0].set(xlabel="Measured training minutes", title="Same training time")
    axes[1].set(xlabel="Cumulative roots (millions)", title="Training work")
    axes[2].set(
        xlabel="Measured training minutes", ylabel="Guided minus uniform",
        title="Paired difference (95% interval)",
    )
    axes[0].legend(frameon=False)
    figure.savefig(FIGURES / "experiment_cfr30_sparse_selector_recovered.png", dpi=170)
    plt.close(figure)


def plot_69_claim() -> None:
    run = ARTIFACTS / "cfr_plus_69_sparse_adaptive" / "20261013-024345"
    training = read_jsonl(run / "training.jsonl")[::40]
    q_fits = read_jsonl(run / "q_fit.jsonl")
    minutes = [row["measured_training_min"] for row in training]
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")

    for player, color in enumerate(("#2563eb", "#ea580c")):
        axes[0].plot(
            minutes, [row["regret_learning_rates"][player] for row in training],
            label=f"Player {player + 1}", color=color, linewidth=1.5,
        )
    axes[0].axhline(1e-5, color="#6b7280", linestyle="--", linewidth=1)
    axes[1].plot(
        minutes,
        [row["action_sampling"]["regret_weight_ess_fraction"] for row in training],
        color="#7c3aed", linewidth=1,
    )
    axes[2].plot(
        [row["measured_training_min"] for row in q_fits],
        [row["validation_mse"] for row in q_fits],
        label="Q256", color="#059669", marker="o", markersize=2,
    )
    axes[2].plot(
        [row["measured_training_min"] for row in q_fits],
        [row["zero_validation_mse"] for row in q_fits],
        label="Zero baseline", color="#6b7280", linestyle="--",
    )
    for axis in axes:
        style(axis)
        axis.set_xlabel("Measured training minutes")
    axes[0].set(yscale="log", ylabel="Regret learning rate", title="Controller hit its floor")
    axes[1].set(
        yscale="log", ylabel="Regret-weight ESS / record count",
        title="Sparse correction weight concentration",
    )
    axes[2].set(yscale="log", ylabel="Held-out action-return MSE", title="Q fitting")
    axes[0].legend(frameon=False)
    axes[2].legend(frameon=False)
    figure.savefig(FIGURES / "experiment_cfr69_sparse_q_diagnostics_recovered.png", dpi=170)
    plt.close(figure)


if __name__ == "__main__":
    plot_30_claim()
    plot_69_claim()
