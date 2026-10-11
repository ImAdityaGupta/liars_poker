#!/usr/bin/env python3
"""Plot the signed regret-fit probe: share of the distance to the ideal (expected table) update closed by one fit."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "data" / "cfr_plus_18_regret_fit_step_probe_20261005" / "probe_O_signed.json"
OUT = ROOT / "docs" / "figures" / "experiment_cfr_plus_18_regret_fit_signed_probe.png"
INK, GRID = "#1f2430", "#e6e8ec"
STEP_COLORS = {24: "#2563EB", 96: "#D97706", 384: "#7C3AED"}
LRS = [1e-3, 3e-4, 1e-4, 3e-5]

data = json.loads(DATA.read_text(encoding="utf-8"))
K = data["scheduled_k"]
groups = defaultdict(list)
for r in data["rows"]:
    if r["k"] == K and r["steps"]:
        groups[(r["player"], r["steps"], r["lr"])].append(r)
table = {r["player"]: r for r in data["rows"] if r["k"] == K and r["steps"] == 0}

fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained", sharex=True)
for col, player in enumerate((1, 2)):
    for row, where in enumerate(("visited", "unvisited")):
        ax = axes[row, col]
        key = f"{where}_share_to_ideal_own"
        for steps, color in STEP_COLORS.items():
            ys = [sum(r[key] for r in groups[(player, steps, lr)]) / len(groups[(player, steps, lr)]) for lr in LRS]
            ax.plot(LRS, ys, color=color, marker="o", markersize=4, linewidth=1.4, label=f"{steps} steps")
        ax.axhline(0, color=INK, linewidth=0.8)
        tshare = table[player][f"{where}_table_share_to_ideal_own"]
        ax.axhline(tshare, color="#6B7280", linestyle=(0, (5, 3)), linewidth=1.1,
                   label="table update" if (row, col) == (0, 0) else None)
        ax.set_xscale("log")
        ax.set_ylim(-2.0, 1.0)
        where_label = "Sets visited this iteration" if where == "visited" else "Sets not visited this iteration"
        ax.set_title(f"Player {player}. {where_label}", loc="left", color=INK, fontsize=10)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if row == 1:
            ax.set_xlabel("Regret-fit learning rate (current recipe: 1e-3, 24 steps)")
for ax in axes[:, 0]:
    ax.set_ylabel("Share of the way to the ideal update\n(1 = perfect, 0 = no change, < 0 = away)")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=9)
fig.suptitle(f"One regret fit from arm O at iteration {data['iteration'] - 1:,} (K={K:,}): does it move the policy towards\n"
             "the policy a perfect table would hold in expectation? Own-reach weighted; values below -2 are clipped.", color=INK, fontsize=10.5)
fig.savefig(OUT, dpi=150)
print(OUT)
