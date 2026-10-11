#!/usr/bin/env python3
"""Plot exact full-tree CFR+ against sampled 18-claim runs (table and neural regrets).

Left: by iteration. Right: by cumulative roots per player. Exact full-tree
CFR+ samples nothing, so it appears only on the left. The rebalanced-root arms
(P, O_inverse_P) also appear only on the left: their player-2 roots expand far
fewer claim edges than player-1 roots, so roots misstate their cost. All neural
arms are compared at equal traversal work in
plot_cfr_plus_18_neural_arms_by_claim_edges.py.

Encoding: colour is the run family; line style is the averaging method
(solid = O4 refit, dashed = exact average, dotted = online average network).
Ablation colours match the 8775 dashboard; O_inverse and O_sqrt use pink and sky blue because 8777's colours clash with 8775's.
"""

from __future__ import annotations

import bisect
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "data"
OUT = ROOT / "docs" / "figures" / "experiment_cfr_plus_18_exact_reference_comparison.png"
INK, GRID = "#1f2430", "#e6e8ec"

GREY, BLACK, BROWN, RED, PINK = "#9CA3AF", "#111827", "#8C564B", "#DC2626", "#F4A3A3"
ABL = {"C": "#2563eb", "F": "#d97706", "O": "#059669", "P": "#9333ea"}
SCHED = {"O_sqrt": "#0EA5E9", "O_inverse": "#DB2777"}
SCH_DIR = "cfr_plus_18_regret_schedules_20261005"
SOLID, DASHED, DOTTED = "-", (0, (5, 3)), (0, (1.2, 2.2))
ABL_DIR = "cfr_plus_18_neural_recipe_ablations_20261005"
FOLLOWUP = "cfr_plus_18_root_o4_followup_20261003"

# Roots schedules: None (no sampling), ("const", K), ("thinned", training file), ("ramp_iter", K0, K1, T).
K4096 = ("const", 4096)
ABL_RAMP = ("ramp_iter", 512, 16384, 20000)

# (label, colour, data file, kind filter, line style, width, roots schedule)
SERIES = [
    ("Exact full-tree CFR+ (exact average)", GREY, "cfr_plus_18_exact_full_tree_reference_20260108.jsonl", None, DASHED, 2.0, None),
    ("Table, K=4,096: exact average (exact4096)", BLACK, "cfr_plus_18_batched_bridge_controls_20260930/exact4096.jsonl", None, DASHED, 1.8, K4096),
    ("Table, K=4,096: O4 (root-O4 follow-up, to 116k)", BLACK, f"{FOLLOWUP}/k4096/evaluations.jsonl", "o4", SOLID, 1.6, K4096),
    ("Table, K ramped by time: exact average", BROWN, f"{FOLLOWUP}/ramp_exact/evaluations.jsonl", "exact", DASHED, 1.6, ("thinned", f"{FOLLOWUP}/ramp_exact/training_thinned.jsonl")),
    ("Table, K ramped by time: O4, 8M reservoir (ramp8m)", BROWN, f"{FOLLOWUP}/ramp8m/evaluations.jsonl", "o4", SOLID, 1.6, ("thinned", f"{FOLLOWUP}/ramp8m/training_thinned.jsonl")),
    ("Neural, K=4,096: exact average (N arm)", RED, "cfr_plus_18_regret_bootstrap_teacher_forced_20261002/N/evaluations.jsonl", "average", DASHED, 1.6, K4096),
    ("Neural, K=4,096: O4 (CPU run)", RED, "cfr_plus_18_neural_o4_cpu_20261001/neural_o4_k4096.jsonl", "o4", SOLID, 1.6, K4096),
    ("Neural, K=4,096: online average (CPU run)", RED, "cfr_plus_18_neural_o4_cpu_20261001/neural_o4_k4096.jsonl", "online", DOTTED, 1.4, K4096),
    ("Neural, K=4,096, weighted MSE: online average [8765]", PINK, "cfr_plus_18_cumulative_conditional4096_full_20260930.jsonl", None, DOTTED, 1.6, K4096),
    ("Neural, K ramped by iteration, 8M: O4, ablation C", ABL["C"], f"{ABL_DIR}/C/evaluations_o4.jsonl", None, SOLID, 2.4, ABL_RAMP),
    ("Neural, K ramped by iteration, 8M: O4, ablation F (features)", ABL["F"], f"{ABL_DIR}/F/evaluations_o4.jsonl", None, SOLID, 2.4, ABL_RAMP),
    ("Neural, K ramped by iteration, 8M: O4, ablation O (call averaging)", ABL["O"], f"{ABL_DIR}/O/evaluations_o4.jsonl", None, SOLID, 2.4, ABL_RAMP),
    ("Neural, K ramped by iteration, 8M: O4, ablation P (rebalanced roots)", ABL["P"], f"{ABL_DIR}/P/evaluations_o4.jsonl", None, SOLID, 2.4, None),
    ("Neural, O + regret lr decaying like t^-1/2 (O_sqrt)", SCHED["O_sqrt"], f"{SCH_DIR}/O_sqrt/evaluations_o4.jsonl", None, SOLID, 2.4, ABL_RAMP),
    ("Neural, O + regret lr decaying like 1/t (O_inverse)", SCHED["O_inverse"], f"{SCH_DIR}/O_inverse/evaluations_o4.jsonl", None, SOLID, 2.8, ABL_RAMP),
    ("Neural, O_inverse + rebalanced roots (combined, paused)", "#65A30D", "cfr_plus_18_combined_recipe_20261006/O_inverse_P/evaluations_o4.jsonl", None, SOLID, 2.8, None),
]


def read(path: str) -> list[dict]:
    return [json.loads(line) for line in (DATA / path).read_text(encoding="utf-8").splitlines() if line.strip()]


def load(path: str, kind: str | None) -> tuple[list[int], list[float]]:
    points = sorted((r["iteration"], r["exploitability"]) for r in read(path)
                    if r.get("exploitability", 0) > 0
                    and (kind is None or r.get("policy_kind", r.get("kind")) == kind))
    return [p[0] for p in points], [p[1] for p in points]


def roots_fn(schedule):
    """Map iteration to half the cumulative roots across both players."""
    if schedule[0] == "const":
        return lambda it: schedule[1] * it
    if schedule[0] == "thinned":
        rows = read(schedule[1])
        its = [r["iteration"] for r in rows]
        cum = [r["cumulative_roots_per_player"] for r in rows]
        return lambda it: cum[min(bisect.bisect_left(its, it), len(its) - 1)]
    _, k0, k1, horizon = schedule
    totals, total = [0], 0
    for t in range(1, 200_001):
        k = k0 + (k1 - k0) * min(t - 1, horizon) / horizon
        k = max(64, round(k / 64) * 64)
        total += k
        totals.append(total)
    return lambda it: totals[it]


fig, axes = plt.subplots(1, 2, figsize=(16, 7.6), layout="constrained")
for label, color, path, kind, style, width, schedule in SERIES:
    x, y = load(path, kind)
    kw = dict(color=color, linestyle=style, linewidth=width * 0.6, solid_capstyle="round", dash_capstyle="round")
    axes[0].plot(x, y, label=label, **kw)
    if schedule is not None:
        to_roots = roots_fn(schedule)
        axes[1].plot([to_roots(i) for i in x], y, **kw)
axes[0].set(xlabel="CFR+ iteration (log)", xlim=(250, 1.3e5))
axes[1].set(xlabel="Cumulative roots per player (log)", xlim=(1e6, 6e8))
axes[0].set_title("By iteration", loc="left", color=INK)
axes[1].set_title("By roots per player (equal-root runs only)", loc="left", color=INK)
for ax in axes:
    ax.set(xscale="log", yscale="log", ylabel="Exact exploitability (log)", ylim=(2.5e-4, 0.04))
    ax.grid(True, which="major", color=GRID, linewidth=0.9)
    ax.grid(True, which="minor", color=GRID, linewidth=0.4)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
style_key = [Line2D([], [], color=INK, linestyle=SOLID, linewidth=1.2, label="O4 refit"),
             Line2D([], [], color=INK, linestyle=DASHED, linewidth=1.2, label="Exact average"),
             Line2D([], [], color=INK, linestyle=DOTTED, linewidth=1.2, label="Online average network")]
axes[0].legend(handles=style_key, title="Line style = averaging", frameon=False, fontsize=9,
               title_fontsize=9, loc="lower left")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False, fontsize=9)
fig.suptitle("18 claims: exact CFR+ against sampled runs (average policy), paused 6 October", color=INK)
fig.savefig(OUT, dpi=150)
print(OUT)
