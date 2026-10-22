"""Plot fresh depth-one exploitability across CFR+ and meta iterations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trend", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    points = json.loads(args.trend.read_text(encoding="utf-8"))["points"]
    if not points:
        raise ValueError("No depth-one scores yet")
    by_meta = {}
    for p in points:
        by_meta.setdefault(int(p["meta_iteration"]), []).append(p)
    fig, (ax, meta_ax) = plt.subplots(1, 2, figsize=(12, 4.2),
                                      gridspec_kw={"width_ratios": [2.4, 1]})
    colors = plt.cm.viridis(np.linspace(.2, .8, max(2, len(by_meta))))
    for color, (meta, rows) in zip(colors, sorted(by_meta.items())):
        rows.sort(key=lambda x: x["cfr_iteration"])
        x = np.asarray([p["cfr_iteration"] for p in rows])
        y = np.asarray([100*p["d1_discovered_exploitability"] for p in rows])
        lo = np.asarray([100*p["d1_exploitability_ci95"][0] for p in rows])
        hi = np.asarray([100*p["d1_exploitability_ci95"][1] for p in rows])
        ax.errorbar(x, y, yerr=[y-lo, hi-y], marker="o", markersize=4,
                    linewidth=2, capsize=2, color=color, label=f"Meta {meta}")
    baseline = [("P22+B", 100*(.5-.459225), "#b269c5"),
                ("Pure B", 100*(.5-.457154), "#ba8432")]
    for name, y, color in baseline:
        ax.axhline(y, color=color, linestyle="--", linewidth=1.3, label=name)
        meta_ax.axhline(y, color=color, linestyle="--", linewidth=1.3)
    ax.set(xlabel="CFR+ iteration", ylabel="P2 win rate - 50% vs fresh depth-one (%)",
           title="Within each meta iteration", xlim=(0, 1020))
    ax.grid(alpha=.2)
    ax.legend(frameon=False, fontsize=8)
    finals = [max(rows, key=lambda x: x["cfr_iteration"])
              for _, rows in sorted(by_meta.items())]
    mx = np.asarray([p["meta_iteration"] for p in finals])
    my = np.asarray([100*p["d1_discovered_exploitability"] for p in finals])
    mlo = np.asarray([100*p["d1_exploitability_ci95"][0] for p in finals])
    mhi = np.asarray([100*p["d1_exploitability_ci95"][1] for p in finals])
    meta_ax.errorbar(mx, my, yerr=[my-mlo, mhi-my], marker="o", capsize=3,
                     color=colors[0], linewidth=2)
    meta_ax.set(xlabel="Meta iteration", title="Final snapshot of each meta iteration",
                xlim=(.5, max(1.5, max(mx)+.5)), xticks=mx)
    meta_ax.grid(alpha=.2)
    if len(finals) == 1:
        meta_ax.text(.04, .96, "One meta iteration so far", transform=meta_ax.transAxes,
                     va="top", ha="left", fontsize=9, color="#555555")
    fig.suptitle("69-claim nested solve: fresh P2 depth-one response", fontsize=13)
    fig.text(.5, .01, "Lower is better. Bars are approximate 95% game-sampling intervals; each snapshot faces its own responder.",
             ha="center", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, .045, 1, .94))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
