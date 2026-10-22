"""Plot exact first-response root mass for a balanced 100-to-200 expansion."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "artifacts/cfr69_first_response_bench_20261020"
OUTPUT = ROOT / "docs/figures/cfr69_first_response_panel_100_to_200_reach.png"


def main() -> None:
    panel = json.loads((DATA / "balanced_first_response_panels.json").read_text())
    roots = [(int(row["c"]), int(row["r"]))
             for row in panel["panels"]["200"]["roots"]]
    names = ("B", "J", "R22")
    files = {"B": "p22_B_first_response_root_mass.json",
             "J": "p22_J_first_response_root_mass.json",
             "R22": "p22_r22_first_response_root_mass.json"}
    reports = {name: json.loads((DATA / files[name]).read_text()) for name in names}
    mass = {name: {(int(row["c"]), int(row["r"])): float(row["game_mass"])
                   for row in reports[name]["all_roots"]} for name in names}

    # The second hundred is already ordered by equal-weight B/J/R22 reach.
    top = roots[100:120]
    fig = plt.figure(figsize=(13.5, 9), layout="constrained")
    axes = fig.subplots(2, 1, height_ratios=[2.2, 1])
    colors = {"B": "#2166ac", "J": "#4daf4a", "R22": "#d95f02"}
    y = np.arange(len(top))
    width = .24
    for offset, name in zip((-width, 0, width), names):
        axes[0].barh(y + offset,
                     [100 * mass[name].get(root, 0) for root in top],
                     height=width, label=name, color=colors[name])
    axes[0].set_yticks(y, [f"({c}, {r})" for c, r in top])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Share of all games reaching this first-response root (%)")
    axes[0].set_title("Highest-ranked roots in the proposed second 100")
    axes[0].grid(axis="x", alpha=.22)
    axes[0].set_axisbelow(True)
    axes[0].legend(ncol=3, loc="lower right", frameon=False)

    categories = ("Existing 100", "Next 100", "Other raises", "P2 calls")
    bar_colors = ("#254b77", "#ba5c22", "#b6c2cc", "#d8d8d8")
    x = np.arange(len(names))
    bottom = np.zeros(len(names))
    for i, category in enumerate(categories):
        vals = []
        for name in names:
            first = sum(mass[name].get(root, 0) for root in roots[:100])
            second = sum(mass[name].get(root, 0) for root in roots[100:200])
            call = float(reports[name]["p2_call_mass"])
            vals.append(100 * (first, second, max(0, 1 - call - first - second), call)[i])
        vals = np.asarray(vals)
        axes[1].bar(x, vals, bottom=bottom, color=bar_colors[i],
                    label=category, width=.6)
        for xi, b, v in zip(x, bottom, vals):
            if v >= 4:
                axes[1].text(xi, b + v / 2, f"{v:.1f}%", ha="center",
                             va="center", fontsize=10,
                             color="white" if i in (0, 1) else "#21303b")
        bottom += vals
    axes[1].set_xticks(x, names)
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("Share of all games (%)")
    axes[1].set_title("Where P1's first response would be needed")
    axes[1].legend(ncol=4, loc="upper center", bbox_to_anchor=(.5, -.15), frameon=False)
    fig.suptitle("P22 opening: exact first-response reach under fixed P2 opponents",
                 fontsize=15, fontweight="bold")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=180, bbox_inches="tight")
    print(OUTPUT)


if __name__ == "__main__":
    main()
