#!/usr/bin/env python3
"""Plot the 18-claim own-action baseline pilot and frozen-policy audit."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    styles = {
        "full": ("Full expansion", "#555555"),
        "none": ("Cap 4, zero baseline", "#2878b5"),
        "call": ("Cap 4, dealt-call baseline", "#d17821"),
        "B": ("B: full + opponent split", "#8e61a6"),
        "D": ("D: cap 4 + opponent split", "#399765"),
    }
    for arm, (label, color) in styles.items():
        folder = args.data_dir / arm
        snapshots = sorted(folder.glob("snapshots/*/COMPLETE.json"))
        if snapshots:
            rows = [json.loads(path.read_text(encoding="utf-8")) for path in snapshots]
            rows.sort(key=lambda row: row["measured_training_min"])
            minutes = [row["measured_training_min"] for row in rows]
            averages = [row["scores"]["average_refit"]["exploitability"] for row in rows]
            currents = [row["scores"]["current"]["exploitability"] for row in rows]
            axes[0].plot(minutes, averages, marker="o", color=color, label=label)
            axes[0].plot(minutes, currents, marker=".", linestyle="--", color=color, alpha=0.55)
        training = folder / "training.jsonl"
        if training.exists():
            rows = [json.loads(line) for line in training.read_text(encoding="utf-8").splitlines()]
            axes[1].plot([row["measured_training_min"] for row in rows],
                         [row["iteration"] for row in rows], color=color, label=label)
    axes[0].set(title="Exact exploitability", xlabel="Measured training minutes",
                ylabel="Exploitability (log scale)")
    axes[0].set_yscale("log")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    axes[1].set(title="Training throughput", xlabel="Measured training minutes",
                ylabel="CFR+ iterations")
    axes[1].grid(alpha=0.25)
    audit = json.loads((args.data_dir / "frozen_audit.json").read_text(encoding="utf-8"))
    bars = [("Zero", "zero"), ("Dealt CALL", "dealt_call"),
            ("Learned", "learned"), ("Oracle", "oracle")]
    values = [audit["variance"][key]["mean_conditional_value_variance"] for _, key in bars]
    axes[2].bar([label for label, _ in bars], values,
                color=["#2878b5", "#d17821", "#429d72", "#555555"])
    axes[2].set(title="Frozen-policy audit", ylabel="Mean conditional estimator variance")
    axes[2].tick_params(axis="x", labelrotation=20)
    axes[2].grid(axis="y", alpha=0.25)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
