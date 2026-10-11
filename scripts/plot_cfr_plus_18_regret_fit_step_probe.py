#!/usr/bin/env python3
"""Plot the regret-fit probe: fit quality at visited sets and drift elsewhere, by steps and learning rate."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "data" / "cfr_plus_18_regret_fit_step_probe_20261005" / "probe_O_sweep.json"
OUT = ROOT / "docs" / "figures" / "experiment_cfr_plus_18_regret_fit_step_probe.png"
INK, GRID = "#1f2430", "#e6e8ec"
LR_COLORS = {1e-3: "#DC2626", 3e-4: "#D97706", 1e-4: "#2563EB", 3e-5: "#7C3AED"}
K = 10816

rows = json.loads(DATA.read_text(encoding="utf-8"))["rows"]
groups = defaultdict(list)
for r in rows:
    if r["k"] == K:
        groups[(r["player"], r["steps"], r["lr"], r["batch"])].append(r)


def mean(player, steps, lr, batch, key):
    if steps == 0:
        rs = groups[(player, 0, 1e-3, 1024)]
    else:
        rs = groups[(player, steps, lr, batch)]
    return sum(r[key] for r in rs) / len(rs)


fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained", sharex=True)
panels = [("visited_policy_tv_to_target_visit_weighted", "Visited sets: policy distance to the new target"),
          ("unvisited_policy_drift_own_reach_weighted", "Sets not visited: policy drift (own-reach weighted)")]
steps = [0, 24, 96, 384]
for col, player in enumerate((1, 2)):
    for row, (key, title) in enumerate(panels):
        ax = axes[row, col]
        for lr, color in LR_COLORS.items():
            for batch, style in ((1024, "-"), (4096, "--")):
                ys = [mean(player, s, lr, batch, key) for s in steps]
                ax.plot([s + 1 for s in steps], ys, color=color, linestyle=style, marker="o", markersize=3,
                        linewidth=1.3, label=f"lr {lr:.0e}, batch {batch}")
        if row == 0:
            start = mean(player, 0, 1e-3, 1024, key)
            ax.axhline(start, color="#6B7280", linewidth=0.9, linestyle=":")
            ax.text(1.1, start * 1.04, "before fitting", color="#6B7280", fontsize=8)
        ax.set_xscale("log")
        ax.set_xticks([s + 1 for s in steps], [str(s) for s in steps])
        ax.set_title(f"Player {player}. {title}", loc="left", color=INK, fontsize=10)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if row == 1:
            ax.set_xlabel("Regret-fit Adam steps in the iteration")
axes[0, 0].set_ylabel("Total variation (visit-weighted)")
axes[1, 0].set_ylabel("Total variation (own-reach weighted)")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=9)
fig.suptitle(f"One regret fit from arm O's checkpoint (iteration 13,000, K={K:,}); current recipe: 24 steps, lr 1e-3, batch 1,024",
             color=INK, fontsize=11)
fig.savefig(OUT, dpi=150)
print(OUT)
