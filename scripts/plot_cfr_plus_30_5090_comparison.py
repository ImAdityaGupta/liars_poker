#!/usr/bin/env python3
"""Compare the current 5090 run with the earlier 30-claim O4 and June policies."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "data" / "cfr_plus_30_claim_first_run_20261003"
OUT = ROOT / "docs" / "figures"
INK = "#172B4D"
GRID = "#E3E8EF"
COLORS = {
    "5090": "#00876C",
    "fork": "#8B3E87",
    "W512": "#3478B8",
    "W2048": "#D97706",
    "June": "#6B7280",
}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def style(ax) -> None:
    ax.set_yscale("log")
    ax.grid(True, which="major", color=GRID, linewidth=0.8)
    ax.grid(True, which="minor", color=GRID, linewidth=0.45, alpha=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=INK)


def plot_series(ax, rows: list[dict], x_by_id: dict[str, float], label: str, color: str,
                *, marker: str = "o", linestyle: str = "-", linewidth: float = 1.8) -> None:
    usable = [r for r in rows if r["id"] in x_by_id]
    usable.sort(key=lambda r: x_by_id[r["id"]])
    if not usable:
        return
    x = [x_by_id[r["id"]] for r in usable]
    y = [r["discovered_exploitability"] for r in usable]
    errors = [r["half_width_95"] for r in usable]
    ax.errorbar(x, y, yerr=errors, color=color, marker=marker, markersize=4,
                capsize=2.5, linewidth=linewidth, linestyle=linestyle, label=label)
    for xx, yy, row in zip(x, y, usable):
        completed = row.get("completed_shards", row.get("target_shards"))
        target = row.get("target_shards", completed)
        if completed is not None and target is not None and completed < target:
            ax.annotate(f"{completed}/{target} shards", (xx, yy), xytext=(5, 6),
                        textcoords="offset points", fontsize=7, color=color)


def main() -> None:
    old_eval = read_json(DATA / "precise_summary_final_vm.json")
    current_eval = read_json(DATA / "5090_eval_summary.json")
    old_w512 = read_jsonl(DATA / "w512_snapshots.jsonl")
    old_w2048 = read_jsonl(DATA / "w2048_snapshots.jsonl")
    current_snapshots = read_jsonl(DATA / "5090_snapshots.jsonl")
    fork_snapshots = read_jsonl(DATA / "5090_fork_snapshots.jsonl")

    old_times: dict[str, float] = {}
    old_iterations: dict[str, float] = {}
    for snapshots in (old_w512, old_w2048):
        for snap in snapshots:
            arm = snap["arm"]
            key = f"{arm}_{snap['snapshot']}_o4"
            old_times[key] = snap["measured_training_min"]
            old_iterations[key] = snap["iteration"]

    current_times: dict[str, float] = {}
    current_iterations: dict[str, float] = {}
    for snap in current_snapshots:
        key = f"cfr30_5090_inverse_rebalanced_20261006_{snap['snapshot']}_average_policy"
        current_times[key] = snap["measured_training_min"]
        current_iterations[key] = snap["iteration"]
    for snap in fork_snapshots:
        key = f"cfr30_5090_lr1e4_fork_0210_20261006_{snap['snapshot']}_average_policy"
        current_times[key] = snap["measured_training_min"]
        current_iterations[key] = snap["iteration"]

    old_o4 = [r for r in old_eval if r.get("kind") == "o4"]
    june = [r for r in old_eval if r.get("kind") == "june"]
    new_rows = [r for r in current_eval if r.get("arm") == "cfr30_5090_inverse_rebalanced_20261006"]
    fork_rows = [r for r in current_eval if r.get("arm") == "cfr30_5090_lr1e4_fork_0210_20261006"]

    fig, ax = plt.subplots(figsize=(10.5, 6.2), layout="constrained")
    for arm, label in (("w512", "Earlier run: W512 regret, O4"),
                       ("w2048", "Earlier run: W2048 regret, O4")):
        series = [r for r in old_o4 if r.get("arm") == arm]
        plot_series(ax, series, old_times, label, COLORS["W512" if arm == "w512" else "W2048"])
    plot_series(ax, new_rows, current_times, "Current RTX 5090 run (W2048 regret, O4)", COLORS["5090"],
                marker="D", linewidth=2.4)
    plot_series(ax, fork_rows, current_times, "5090 fork: regret LR 1e-4 after 210 min", COLORS["fork"],
                marker="o", linewidth=2.4)
    for index, row in enumerate(june):
        ax.errorbar(60, row["discovered_exploitability"], yerr=row["half_width_95"],
                    color=COLORS["June"], marker="s", markersize=5, capsize=2.5,
                    linestyle="none", label="June policies (online, 60 min)" if index == 0 else None)
    style(ax)
    ax.set(xlabel="Measured CFR+ training time (minutes)", ylabel="Depth-2 exploitability found (lower bound)")
    ax.set_title("30-claim policies: depth-2 paired expectimax evaluation", loc="left", color=INK, weight="bold")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.text(0.01, 0.015, "Bars: 95% Monte Carlo interval for the fixed responder's score; not its gap to true best response.",
            transform=ax.transAxes, fontsize=8, color="#526176")
    fig.savefig(OUT / "experiment_cfr_plus_30_5090_vs_previous_time.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10.5, 6.2), layout="constrained")
    for arm, label in (("w512", "Earlier run: W512 regret, O4"),
                       ("w2048", "Earlier run: W2048 regret, O4")):
        series = [r for r in old_o4 if r.get("arm") == arm]
        plot_series(ax, series, old_iterations, label, COLORS["W512" if arm == "w512" else "W2048"])
    plot_series(ax, new_rows, current_iterations, "Current RTX 5090 run (W2048 regret, O4)", COLORS["5090"],
                marker="D", linewidth=2.4)
    plot_series(ax, fork_rows, current_iterations, "5090 fork: regret LR 1e-4 after 210 min", COLORS["fork"],
                marker="o", linewidth=2.4)
    style(ax)
    ax.set_xscale("log")
    ax.set(xlabel="CFR+ training iterations (log scale)", ylabel="Depth-2 exploitability found (lower bound)")
    ax.set_title("Depth-2 score by iteration (log-log)", loc="left", color=INK, weight="bold")
    ax.legend(frameon=False, fontsize=8)
    ax.text(0.01, 0.015, "June policies omitted: their 60-minute checkpoint iteration counts were not retained.",
            transform=ax.transAxes, fontsize=8, color="#526176")
    fig.savefig(OUT / "experiment_cfr_plus_30_5090_vs_previous_iterations.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9.5, 5.8), layout="constrained")
    w2048 = [row for row in old_o4 if row.get("arm") == "w2048"]
    plot_series(ax, w2048, old_iterations, "Earlier W2048", COLORS["W2048"])
    plot_series(ax, new_rows, current_iterations, "RTX 5090 original trajectory", COLORS["5090"],
                marker="D", linewidth=2.4)
    style(ax)
    ax.set(xlim=(0, 25_000),
           xlabel="CFR+ training iterations", ylabel="Depth-2 exploitability found (lower bound)")
    ax.set_title("W2048 and RTX 5090: observed iteration overlap", loc="left", color=INK, weight="bold")
    ax.legend(frameon=False)
    ax.text(0.01, 0.015, "At a matched iteration, the earlier run used more roots per iteration.",
            transform=ax.transAxes, fontsize=8, color="#526176")
    fig.savefig(OUT / "experiment_cfr_plus_30_5090_iteration_overlap.png", dpi=170)
    plt.close(fig)
    print(OUT / "experiment_cfr_plus_30_5090_vs_previous_time.png")
    print(OUT / "experiment_cfr_plus_30_5090_vs_previous_iterations.png")
    print(OUT / "experiment_cfr_plus_30_5090_iteration_overlap.png")


if __name__ == "__main__":
    main()
