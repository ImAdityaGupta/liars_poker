"""Plot measured Q column overhead and the long-worker memory check."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    root = Path("artifacts/cfr69_q_end_to_end_20261024")
    before = json.loads((root / "baseline_uniform512.summary.json").read_text())
    after = json.loads((root / "optimized_uniform512.summary.json").read_text())
    long = json.loads((root / "optimized_uniform2048.summary.json").read_text())
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), constrained_layout=True)
    colors = ("#e69b44", "#367ca2", "#969da9")
    for index, item in enumerate((before, after)):
        phases = item["phase_seconds_per_root"]
        values = [phases["draw"], phases["rollout"],
                  sum(v for k, v in phases.items() if k not in ("draw", "rollout"))]
        bottom = 0
        for value, color, label in zip(values, colors, ("Draws + allocation", "Rollout", "Other")):
            axes[0].bar(index, value, bottom=bottom, color=color, width=.58,
                        label=label if index == 0 else None)
            bottom += value
        axes[0].text(index, bottom + .04, f"{bottom:.2f} s", ha="center", weight="bold")
    axes[0].set_xticks([0, 1], ["Previous", "Optimized"])
    axes[0].set_ylabel("Worker seconds per public root")
    axes[0].set_ylim(0, 1.9)
    axes[0].set_title("Where the work went\n512 identical sampled roots")
    axes[0].legend(frameon=False, loc="upper right", fontsize=9)

    wall = [before["wall_seconds"], after["wall_seconds"]]
    axes[1].bar([0, 1], wall, width=.58, color=["#969da9", "#367ca2"])
    for i, value in enumerate(wall):
        axes[1].text(i, value + 4, f"{value:.1f} s", ha="center", weight="bold")
    axes[1].set_xticks([0, 1], ["Previous", "Optimized"])
    axes[1].set_ylim(0, 185)
    axes[1].set_ylabel("Elapsed seconds, eight workers")
    axes[1].set_title(f"{wall[0] / wall[1]:.2f}x end-to-end speedup\n7,249,920 saved values identical")

    memory = []
    for wid in range(8):
        records = [json.loads(line) for line in
                   (root / "optimized_uniform2048" / f"roots_{wid}.jsonl").read_text().splitlines()]
        points = [(i + 1, r["rss_bytes"] / 1e9) for i, r in enumerate(records) if "rss_bytes" in r]
        x, y = np.asarray(points).T
        axes[2].plot(x, y, lw=1.5, alpha=.8)
        memory.append({"worker": wid, "first_rss_gb": float(y[0]),
                       "last_rss_gb": float(y[-1]), "max_checkpoint_rss_gb": float(y.max())})
    axes[2].axvline(40, ls="--", color="#9b584d", lw=1)
    axes[2].text(44, .5, "Old restart interval", color="#9b584d", fontsize=9)
    axes[2].set_xlabel("Roots completed by each worker")
    axes[2].set_ylabel("Worker resident memory (GB)")
    axes[2].set_ylim(0, 4.5)
    axes[2].set_title("2,048-root memory check\nEight workers, 256 roots each")
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.15)
    figure = Path("docs/figures/cfr69_q_end_to_end_20261024.png")
    fig.savefig(figure, dpi=180)
    report = {"paired_wall_speedup": wall[0] / wall[1],
              "long_roots_per_second": long["roots"] / long["wall_seconds"],
              "projected_column_hours": 52394 * long["wall_seconds"] / long["roots"] / 3600,
              "memory": memory}
    figure.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
