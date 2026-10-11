#!/usr/bin/env python3
"""Plot the 18-claim hand-against-hand matrix: P(opener wins) for each pair of starting hands.

Exact, under ramp8m playing itself. Blue cells favour the opener, orange the responder.
Unpaired hands come first, then pairs. The subtitle gives the largest cell difference
from O_inverse_P, the second policy in the same file.

Reads docs/data/cfr_plus_18_hand_values_20261009/hand_values.json from
scripts/hand_values_exact.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "data" / "cfr_plus_18_hand_values_20261009" / "hand_values.json"
OUT = ROOT / "docs" / "figures" / "explainer_starting_hand_matrix_18_claim.png"
INK, MUTED, GRID, SURFACE = "#1f2430", "#6b6f78", "#e6e8ec", "#fcfcfb"
OPENER, RESPONDER, MID = "#2a78d6", "#eb6834", "#ecebe8"

ramp8m, other = json.loads(DATA.read_text())
labels = ramp8m["hand_labels"]
order = sorted(range(len(labels)), key=lambda i: (labels[i][0] == labels[i][1], labels[i]))
V = np.array(ramp8m["V_opener_win"])[np.ix_(order, order)]
diff = np.abs(V - np.array(other["V_opener_win"])[np.ix_(order, order)])
names = [labels[i] for i in order]
opener_win = {h["hand"]: h["opener_win"] for h in ramp8m["hands"]}
responder_win = {h["hand"]: h["responder_win"] for h in ramp8m["hands"]}

cmap = LinearSegmentedColormap.from_list("seat", [RESPONDER, MID, OPENER])
plt.rcParams.update({"font.size": 10, "text.color": INK, "xtick.color": INK, "ytick.color": INK})
fig, ax = plt.subplots(figsize=(8.6, 8.4), facecolor=SURFACE)
ax.set_facecolor(SURFACE)
ax.imshow(V, cmap=cmap, vmin=0, vmax=1)
for r in range(len(names)):
    for c in range(len(names)):
        v = V[r, c]
        ax.text(c, r, f"{100 * v:.0f}", ha="center", va="center", fontsize=10,
                color="white" if abs(v - 0.5) > 0.38 else INK)
# 2px surface gaps between cells, and a heavier rule between unpaired hands and pairs.
for x in np.arange(-0.5, len(names), 1):
    ax.axhline(x, color=SURFACE, linewidth=2)
    ax.axvline(x, color=SURFACE, linewidth=2)
split = sum(n[0] != n[1] for n in names) - 0.5
ax.axhline(split, color=INK, linewidth=1.2)
ax.axvline(split, color=INK, linewidth=1.2)

ax.set_xticks(range(len(names)))
ax.set_yticks(range(len(names)))
ax.set_xticklabels([f"{n}\n{100 * responder_win[n]:.0f}%" for n in names])
ax.set_yticklabels([f"{n}   {100 * opener_win[n]:.0f}%" for n in names])
ax.xaxis.tick_top()
ax.xaxis.set_label_position("top")
ax.tick_params(length=0)
for side in ax.spines.values():
    side.set_visible(False)
ax.set_xlabel("Responder's hand  (and its P(win) as responder, averaged over openers)", color=MUTED, labelpad=10)
ax.set_ylabel("Opener's hand  (and its P(win) as opener)", color=MUTED)

fig.suptitle("18 claims: P(opener wins), hand against hand  (ramp8m playing itself; exact)",
             x=0.04, ha="left", color=INK, fontsize=12.5, fontweight="bold")
fig.text(0.04, 0.925,
         f"Blue: opener usually wins. Orange: responder usually wins. Numbers are percentages.\n"
         f"Margins are each hand's blocker-weighted average, as in the hand table. O_inverse_P gives\n"
         f"the same grid to within {100 * diff.max():.0f} points (mean {100 * diff.mean():.1f}).",
         color=MUTED, fontsize=9.5, va="top")
fig.subplots_adjust(left=0.13, right=0.97, top=0.76, bottom=0.03)
fig.savefig(OUT, dpi=160, facecolor=SURFACE)
print(OUT)
