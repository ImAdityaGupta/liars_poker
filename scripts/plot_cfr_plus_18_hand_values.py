#!/usr/bin/env python3
"""Plot each 18-claim starting hand's P(win) as opener and as responder (ramp8m self-play).

Left: one row per hand, opener and responder win probability joined by a line,
sorted by the average of the two seats, with the deal-weighted average at the bottom.
Right: the same hands as points (opener on x, responder on y, area by deal
frequency). Above the diagonal a hand does better as responder; below it, as opener.
An inset zooms in on the tight cluster of unpaired hands.

Reads docs/data/cfr_plus_18_hand_values_20261009/hand_values.json from
scripts/hand_values_exact.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import mark_inset

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "data" / "cfr_plus_18_hand_values_20261009" / "hand_values.json"
OUT = ROOT / "docs" / "figures" / "explainer_starting_hand_values_18_claim.png"
INK, MUTED, GRID, SURFACE = "#1f2430", "#6b6f78", "#e6e8ec", "#fcfcfb"
OPENER, RESPONDER = "#2a78d6", "#eb6834"

result = json.loads(DATA.read_text())[0]  # ramp8m
hands = result["hands"]
for h in hands:
    h["avg"] = 0.5 * (h["opener_win"] + h["responder_win"])
hands.sort(key=lambda h: h["avg"])
open_avg = sum(h["deal_prob"] * h["opener_win"] for h in hands)
resp_avg = sum(h["deal_prob"] * h["responder_win"] for h in hands)

plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK})
fig, (ax, sc) = plt.subplots(1, 2, figsize=(13.5, 6.2), gridspec_kw={"width_ratios": [1, 1.05], "wspace": 0.22},
                             facecolor=SURFACE)
for a in (ax, sc):
    a.set_facecolor(SURFACE)
    for side in ("top", "right"):
        a.spines[side].set_visible(False)

# Left: dumbbells.
rows = [("avg", None)] + [(h["hand"], h) for h in hands]
for y, (name, h) in enumerate(rows):
    o, r = (open_avg, resp_avg) if h is None else (h["opener_win"], h["responder_win"])
    ax.plot([o, r], [y, y], color=GRID if h else MUTED, linewidth=3, solid_capstyle="round", zorder=1)
    for x, colour in ((o, OPENER), (r, RESPONDER)):
        ax.scatter(x, y, s=95 if h else 120, color=colour, edgecolor=SURFACE, linewidth=2, zorder=3,
                   marker="o" if h else "D")
    if h is None or name in ("44", "11"):
        for x, colour, side in ((o, OPENER, -1 if o < r else 1), (r, RESPONDER, 1 if o < r else -1)):
            ax.annotate(f"{100 * x:.1f}%", (x, y), xytext=(9 * side, 0), textcoords="offset points",
                        ha="left" if side > 0 else "right", va="center", fontsize=9, color=INK,
                        fontweight="bold" if h is None else "normal")
ax.set_yticks(range(len(rows)))
ax.set_yticklabels(["Average\nover deals"] + [f"{h['hand']}   ({100 * h['deal_prob']:.0f}%)" for h in hands])
for label in ax.get_yticklabels()[:1]:
    label.set_fontweight("bold")
    label.set_color(INK)
ax.axhline(0.5, color=GRID, linewidth=1)
ax.axvline(0.5, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=0)
ax.set_xlim(0.3, 0.95)
ax.set_ylim(-0.6, len(rows) - 0.4)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.grid(axis="x", color=GRID, linewidth=0.8)
ax.set_axisbelow(True)
ax.tick_params(axis="y", length=0)
ax.set_xlabel("P(win)")
ax.set_title("P(win) by hand and seat  (hand, deal frequency)", loc="left", color=INK, fontsize=11)
ax.legend(handles=[Line2D([], [], marker="o", linestyle="", color=OPENER, markersize=8, label="As opener"),
                   Line2D([], [], marker="o", linestyle="", color=RESPONDER, markersize=8, label="As responder")],
          loc="lower right", frameon=False)
ax.text(0.505, len(rows) - 0.75, "50%", color=MUTED, fontsize=8.5)


# Right: seat map.
def seat_map(axis, label_offsets, size_scale, labels):
    lo, hi = 0.0, 1.0
    axis.plot([lo, hi], [lo, hi], color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=0)
    for h in hands:
        colour = RESPONDER if h["responder_win"] > h["opener_win"] else OPENER
        axis.scatter(h["opener_win"], h["responder_win"], s=size_scale * h["deal_prob"], color=colour,
                     alpha=0.9, edgecolor=SURFACE, linewidth=2, zorder=3)
        if h["hand"] not in labels:
            continue
        dx, dy = label_offsets.get(h["hand"], (8, 6))
        axis.annotate(labels[h["hand"]], (h["opener_win"], h["responder_win"]), xytext=(dx, dy), textcoords="offset points",
                      fontsize=9.5, color=INK, fontweight="bold")
    axis.scatter(open_avg, resp_avg, s=90, marker="D", color=INK, edgecolor=SURFACE, linewidth=2, zorder=4)


seat_map(sc, {"44": (-24, -4), "33": (9, -3), "22": (2, -17), "11": (-22, -4)}, 2600,
         {"44": "44", "33": "33", "22": "22", "11": "11"})
sc.annotate("average hand\n53.7% / 46.3%", (open_avg, resp_avg), xytext=(0.455, 0.53), textcoords="data",
            fontsize=9, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8))
sc.set_xlim(0.44, 0.9)
sc.set_ylim(0.33, 0.93)
for a in (sc,):
    a.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
sc.grid(color=GRID, linewidth=0.8)
sc.set_axisbelow(True)
sc.set_xlabel("P(win) as opener")
sc.set_ylabel("P(win) as responder")
sc.set_title("Seat map: above the diagonal, a hand prefers to respond", loc="left", color=INK, fontsize=11)
sc.text(0.665, 0.682, "equal in both seats", ha="center", va="bottom", rotation=33.5, rotation_mode="anchor", fontsize=8.5, color=MUTED)
sc.text(0.47, 0.905, "pairs: better as responder", color=RESPONDER, fontsize=9.5, fontweight="bold")
sc.text(0.885, 0.338, "unpaired: better as opener", color=OPENER, fontsize=9.5, fontweight="bold", ha="right")

inset = sc.inset_axes([0.56, 0.17, 0.4, 0.36])
inset.set_facecolor(SURFACE)
seat_map(inset, {"12": (7, 3), "13": (-6, -16), "14": (7, 2), "24": (-20, -12), "34": (7, -4)}, 1100,
         {"12": "12", "13": "13 & 23", "14": "14", "24": "24", "34": "34"})
inset.set_xlim(0.485, 0.535)
inset.set_ylim(0.364, 0.414)
inset.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
inset.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
inset.tick_params(labelsize=8)
inset.grid(color=GRID, linewidth=0.6)
for side in inset.spines.values():
    side.set_color(MUTED)
    side.set_linewidth(0.8)
mark_inset(sc, inset, loc1=2, loc2=3, fc="none", ec=MUTED, linewidth=0.7)

fig.suptitle("18 claims: which starting hands win, and from which seat  (ramp8m playing itself; exact)",
             x=0.06, ha="left", color=INK, fontsize=13, fontweight="bold")
fig.text(0.06, 0.925, "Point area is proportional to how often the hand is dealt. Opener wins 53.7% overall, "
         "the game value.", color=MUTED, fontsize=9.5)
fig.subplots_adjust(left=0.1, right=0.98, top=0.86, bottom=0.1)
fig.savefig(OUT, dpi=160, facecolor=SURFACE)
print(OUT)
