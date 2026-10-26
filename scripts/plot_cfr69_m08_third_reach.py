"""Plot P1 third-decision reach from discover_cfr69_third_roots.py output."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("discovery", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--actual-coverage", action="append", nargs=2,
                        metavar=("LABEL", "ROOTS_NPY"), default=[])
    args = parser.parse_args()

    data = json.loads(args.discovery.read_text(encoding="utf-8"))
    result = data["results"]["D1"]
    reach = float(result["third_decision_reach_mass"])
    masses = np.array([root["mass"] for root in result["roots"]], dtype=float)
    cumulative = np.cumsum(masses)
    ranks = np.arange(1, len(masses) + 1)
    for label, path in args.actual_coverage:
        roots = {tuple(int(value) for value in row)
                 for row in np.load(path)}
        covered = sum(float(root["mass"]) for root in result["roots"]
                      if tuple(root["history"]) in roots)
        print(f"{label}: {len(roots)} saved roots; "
              f"{100 * covered:.3f}% of all games; "
              f"{100 * covered / reach:.1f}% of third-decision reach")

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.5, 4.4),
                                  gridspec_kw={"width_ratios": [0.8, 1.2]})
    fig.suptitle("M08+B versus its own depth-one responder", fontsize=15,
                 fontweight="bold")

    ax0.bar([0, 1], [100 * (1 - reach), 100 * reach],
            color=["#94a3b8", "#0d9488"], width=0.6)
    ax0.set_xticks([0, 1], ["Ends before\nP1's third decision",
                             "Reaches P1's\nthird decision"])
    ax0.set_ylabel("Share of games (%)")
    ax0.set_ylim(0, 105)
    for x, value in enumerate([1 - reach, reach]):
        ax0.text(x, 100 * value + 2, f"{100 * value:.2f}%",
                 ha="center", fontweight="bold")

    ax1.plot(ranks, 100 * cumulative, color="#0d9488", linewidth=2.3)
    ax1.axhline(100 * reach, color="#475569", linestyle="--", linewidth=1,
                label=f"All third-decision roots: {100 * reach:.2f}%")
    for top_n, color in [(100, "#7c3aed"), (500, "#ea580c")]:
        if top_n <= len(ranks):
            value = cumulative[top_n - 1]
            ax1.scatter([top_n], [100 * value], color=color, zorder=3)
            ax1.annotate(f"Top {top_n}: {100 * value:.2f}% of games",
                         (top_n, 100 * value), xytext=(8, -18 if top_n == 100 else 9),
                         textcoords="offset points", color=color)
    ax1.set_xlabel("Number of most reached public histories included")
    ax1.set_ylabel("Cumulative share of all games (%)")
    ax1.set_xlim(0, max(len(ranks), 500))
    ax1.set_ylim(0, max(100 * reach * 1.13, 1))
    ax1.legend(loc="lower right", frameon=False)
    ax1.grid(axis="y", color="#e2e8f0")
    fig.text(0.5, 0.01,
             f"{result['games']:,} sampled deals; each continuing path is weighted by its surviving call probability.",
             ha="center", fontsize=9, color="#475569")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
