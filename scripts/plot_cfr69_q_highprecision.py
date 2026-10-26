"""Plot high-sample Q01/Q02 snapshot curves and frozen cross-attacks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def score(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["FIRST_B"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8),
                                   gridspec_kw={"width_ratios": [1.65, 1]})
    colors = {"q01": "#168aad", "q02": "#d17a22"}
    final = {}
    for tag in ("q01", "q02"):
        curve = args.root / f"evaluation_{tag}" / "checkpoint_curve"
        points = [(iteration, score(curve / f"snapshot_{iteration:05d}" /
                                    "metrics.json"))
                  for iteration in range(200, 2001, 200)]
        x = np.array([iteration for iteration, _ in points])
        y = np.array([100 * (1 - item["p1_win"]) for _, item in points])
        low = np.array([100 * (1 - item["p1_win_ci95"][1]) for _, item in points])
        high = np.array([100 * (1 - item["p1_win_ci95"][0]) for _, item in points])
        ax.fill_between(x, low, high, color=colors[tag], alpha=0.16, linewidth=0)
        ax.plot(x, y, marker="o", markersize=4, linewidth=2, color=colors[tag],
                label=tag.upper())
        final[tag] = points[-1][1]
    ax.set(xlabel="CFR+ updates", ylabel="P2 win vs own fresh P1 D1 (%)",
           title="Whole-game responder score")
    ax.set_xticks(np.arange(200, 2001, 400))
    ax.grid(alpha=0.18)
    ax.legend(frameon=False)
    ax.text(0.02, 0.02,
            "65,536 games per point; 524,288 at 2,000\nShading: 95% game-sampling CI",
            transform=ax.transAxes, fontsize=9, va="bottom", color="#4a5561")

    cross = args.root / "cross_attack_q01_q02_20261024"
    scores = [
        [final["q01"], score(cross / "q01_vs_q02_d1" / "metrics.json")],
        [score(cross / "q02_vs_q01_d1" / "metrics.json"), final["q02"]],
    ]
    wins = np.array([[100*(1-item["p1_win"]) for item in row] for row in scores])
    image = ax2.imshow(wins, cmap="YlGnBu", vmin=46.8, vmax=49.2, aspect="auto")
    ax2.set_xticks([0, 1], ["D1(Q01)", "D1(Q02)"])
    ax2.set_yticks([0, 1], ["Q01", "Q02"])
    ax2.set(xlabel="Frozen P1 depth-one attacker", ylabel="P2 policy",
            title="Cross-attack at final snapshots")
    for i in range(2):
        for j in range(2):
            item = scores[i][j]
            half = 50*(item["p1_win_ci95"][1]-item["p1_win_ci95"][0])
            color = "#071622" if wins[i, j] < 48.1 else "white"
            ax2.text(j, i, f"{wins[i,j]:.3f}%\n±{half:.3f} pp",
                     ha="center", va="center", fontsize=11, fontweight="bold",
                     color=color)
            if i == j:
                ax2.add_patch(plt.Rectangle((j-.49, i-.49), .98, .98,
                                            fill=False, edgecolor="#de8f26",
                                            linewidth=2.5))
    fig.colorbar(image, ax=ax2, fraction=0.05, pad=0.04, label="P2 win (%)")
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, bbox_inches="tight")
    print(args.output)


if __name__ == "__main__":
    main()
