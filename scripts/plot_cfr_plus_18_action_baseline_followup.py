#!/usr/bin/env python3
"""Plot exact policy scores for matched C baseline continuations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def scores(root: Path, arm: str) -> list[dict]:
    return [json.loads(path.read_text(encoding="utf-8"))
            for path in sorted((root / arm / "snapshots").glob("*/COMPLETE.json"))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    start = scores(args.data_dir, "none")[-1]
    for arm, label, color in (
        ("control_resume", "Zero baseline", "#2878b5"),
        ("learned", "Frozen learned-Q baseline", "#db4190"),
    ):
        rows = [start, *scores(args.data_dir, arm)]
        for policy, style, opacity in (("average_refit", "-", 1), ("current", "--", 0.55)):
            values = [row["scores"][policy]["exploitability"] for row in rows]
            for axis, field in zip(axes, ("measured_training_min", "iteration")):
                axis.plot([row[field] for row in rows], values, style, marker="o",
                          color=color, alpha=opacity,
                          label=f"{label}: {'average' if policy == 'average_refit' else 'current'}")
    axes[0].set(xlabel="Measured training minutes", ylabel="Exact exploitability")
    axes[1].set(xlabel="CFR+ iteration", ylabel="Exact exploitability")
    for axis in axes:
        axis.set_yscale("log")
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
