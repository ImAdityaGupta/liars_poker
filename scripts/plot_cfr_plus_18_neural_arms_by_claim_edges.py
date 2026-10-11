#!/usr/bin/env python3
"""Plot the 18-claim neural arms against cumulative claim edges (traversal work).

Roots are not a fair cost unit across arms with rebalanced roots: a player-2 root
expands far fewer claim edges than a player-1 root. Cumulative claim edges count
the traverser expansions that drive traversal cost, so all neural arms share one
x-axis. Table runs do not log edges and are left out.

Left: O4 exploitability. Right: its split by seat for C, P, O_inverse and
O_inverse_P (solid = due to player 2's strategy, dashed = due to player 1's).
Also prints O4 exploitability at matched edges, slopes and per-arm work ratios.
"""

from __future__ import annotations

import bisect
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "data"
OUT = ROOT / "docs" / "figures" / "experiment_cfr_plus_18_neural_arms_by_claim_edges.png"
INK, GRID = "#1f2430", "#e6e8ec"
V = 0.5373
ABL = "cfr_plus_18_neural_recipe_ablations_20261005"
SCH = "cfr_plus_18_regret_schedules_20261005"
COMB = "cfr_plus_18_combined_recipe_20261006"
SOLID, DASHED = "-", (0, (5, 3))

# (arm, label, colour, folder); colours match the exact reference comparison.
ARMS = [
    ("C", "C (control)", "#2563eb", f"{ABL}/C"),
    ("F", "F (features)", "#d97706", f"{ABL}/F"),
    ("O", "O (call averaging)", "#059669", f"{ABL}/O"),
    ("P", "P (rebalanced roots)", "#9333ea", f"{ABL}/P"),
    ("O_sqrt", "O_sqrt (O + lr like t^-1/2)", "#0EA5E9", f"{SCH}/O_sqrt"),
    ("O_inverse", "O_inverse (O + lr like 1/t)", "#DB2777", f"{SCH}/O_inverse"),
    ("O_inverse_P", "O_inverse_P (O_inverse + rebalanced roots)", "#65A30D", f"{COMB}/O_inverse_P"),
]
SEAT_ARMS = ("C", "P", "O_inverse", "O_inverse_P")


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def work_fn(folder: str):
    rows = read(DATA / folder / "training_work_thinned.jsonl")
    its = [r["iteration"] for r in rows]
    edges = [r["cumulative_claim_edges"] for r in rows]
    roots = [sum(r["cumulative_roots"]) for r in rows]
    regret = [sum(r["cumulative_regret_records"]) for r in rows]

    def at(series, it):
        i = bisect.bisect_left(its, it)
        if i < len(its) and its[i] == it:
            return series[i]
        lo, hi = its[i - 1], its[i]
        return series[i - 1] + (series[i] - series[i - 1]) * (it - lo) / (hi - lo)

    return (lambda it: at(edges, it)), (lambda it: at(roots, it)), (lambda it: at(regret, it)), its[-1]


def interp(points, x):
    points = sorted(points)
    if x < points[0][0] or x > points[-1][0]:
        return None
    for (a, ea), (b, eb) in zip(points, points[1:]):
        if a <= x <= b:
            w = (math.log(x) - math.log(a)) / (math.log(b) - math.log(a))
            return math.exp(math.log(ea) + w * (math.log(eb) - math.log(ea)))
    return None


series = {}
for arm, label, colour, folder in ARMS:
    edges, roots, regret, last = work_fn(folder)
    evals = sorted((r["iteration"], r) for r in read(DATA / folder / "evaluations_o4.jsonl")
                   if r.get("exploitability", 0) > 0 and r["iteration"] <= last)
    series[arm] = [(edges(it), r) for it, r in evals]
    print(f"{arm}: final it {last}, edges {edges(last) / 1e9:.2f}B, roots {roots(last) / 1e6:.0f}M, "
          f"regret records {regret(last) / 1e6:.0f}M, edges per root {edges(last) / roots(last):.0f}")

print("\nO4 exploitability at matched cumulative claim edges (both players):")
marks = [0.5e9, 1e9, 2e9, 4e9, 8e9, 12e9, 15.5e9]
for x in marks:
    cells = []
    for arm, *_ in ARMS:
        v = interp([(e, r["exploitability"]) for e, r in series[arm]], x)
        cells.append(f"{arm}={v:.5f}" if v else f"{arm}=-")
    print(f"{x / 1e9:5.1f}B", " ".join(cells))
for a, b in [(1e9, 4e9), (4e9, 15.5e9)]:
    print(f"slope {a / 1e9:.0f}-{b / 1e9:.1f}B", {
        arm: round((math.log(interp(pts, b)) - math.log(interp(pts, a))) / (math.log(b) - math.log(a)), 2)
        for arm, *_ in ARMS
        if (pts := [(e, r["exploitability"]) for e, r in series[arm]]) and interp(pts, a) and interp(pts, b)})

fig, axes = plt.subplots(1, 2, figsize=(15, 6.8), layout="constrained")
for arm, label, colour, _ in ARMS:
    pts = series[arm]
    width = 2.0 if arm in ("O_inverse", "O_inverse_P") else 1.5
    axes[0].plot([e for e, _ in pts], [r["exploitability"] for _, r in pts], color=colour,
                 linewidth=width, label=label, solid_capstyle="round")
    if arm in SEAT_ARMS:
        x = [e for e, _ in pts]
        axes[1].plot(x, [max(r["p_first"] - V, 1e-6) for _, r in pts], color=colour, linewidth=1.6,
                     linestyle=SOLID, solid_capstyle="round")
        axes[1].plot(x, [max(r["p_second"] - (1 - V), 1e-6) for _, r in pts], color=colour,
                     linewidth=1.6, linestyle=DASHED, dash_capstyle="round")
axes[0].set(ylabel="Exact exploitability, O4 (log)", ylim=(6e-4, 0.03))
axes[0].set_title("All neural arms", loc="left", color=INK)
axes[1].set(ylabel="Exploitability due to one player's strategy (log)", ylim=(2.5e-4, 0.015))
axes[1].set_title("By seat: C, P, O_inverse, O_inverse_P", loc="left", color=INK)
for ax in axes:
    ax.set(xscale="log", yscale="log", xlabel="Cumulative claim edges expanded, both players (log)",
           xlim=(1e8, 2.3e10))
    ax.grid(True, which="major", color=GRID, linewidth=0.9)
    ax.grid(True, which="minor", color=GRID, linewidth=0.4)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
axes[1].legend(handles=[Line2D([], [], color=INK, linestyle=SOLID, label="Player 2's strategy"),
                        Line2D([], [], color=INK, linestyle=DASHED, label="Player 1's strategy")],
               frameon=False, fontsize=9, loc="lower left")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False, fontsize=9)
fig.suptitle("18 claims: neural arms at equal traversal work (O4 average policy)", color=INK)
fig.savefig(OUT, dpi=150)
print(OUT)
