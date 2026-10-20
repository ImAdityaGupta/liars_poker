#!/usr/bin/env python3
"""Plot paired current/recent policy scores against historical O4."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = json.loads(args.summary.read_text(encoding="utf-8"))["results"]
    names = [name for name in ("historical", "current", "recent") if name in results]
    labels = {"historical": "Historical O4", "current": "Current", "recent": "Recent mixture"}
    colors = {"historical": "#64748b", "current": "#d97706", "recent": "#2563eb"}
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for index, name in enumerate(names):
        score = results[name]["score"]
        axes[0].errorbar(index, score["mean"],
                         yerr=[[score["mean"] - score["low"]],
                               [score["high"] - score["mean"]]],
                         fmt="o", capsize=4, color=colors[name])
        if name != "historical":
            difference = results[name]["paired_delta_from_historical"]
            axes[1].errorbar(index - 1, difference["mean"],
                             yerr=[[difference["mean"] - difference["low"]],
                                   [difference["high"] - difference["mean"]]],
                             fmt="o", capsize=4, color=colors[name])
    axes[0].set_xticks(range(len(names)), [labels[name] for name in names])
    axes[0].set_ylabel("Depth-one CALL discovered exploitability")
    axes[0].set_yscale("log")
    axes[1].set_xticks(range(max(0, len(names) - 1)),
                       [labels[name] for name in names if name != "historical"])
    axes[1].set_ylabel("Paired difference from historical O4")
    axes[1].axhline(0, color="#334155", linewidth=1)
    for axis in axes:
        axis.grid(alpha=0.2, axis="y")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=180)


if __name__ == "__main__":
    main()
