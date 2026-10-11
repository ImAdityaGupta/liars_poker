#!/usr/bin/env python3
"""Figure for the neural-recipe lessons explainer: O4 exploitability by samples, and player 2's share over time.

Colours follow the 8775 dashboard for C, O and P, and the 8777 dashboard for O_inverse (amber).
O_sqrt uses cyan because 8777's blue is C's colour on 8775. F is omitted for clarity.
"""
from __future__ import annotations

import bisect
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "data"
OUT = ROOT / "docs" / "figures" / "explainer_cfr_plus_18_neural_recipe_lessons.png"
INK, GRID = "#1f2430", "#e6e8ec"
V_STAR = 0.5373
ABL = DATA / "cfr_plus_18_neural_recipe_ablations_20261005"
SCH = DATA / "cfr_plus_18_regret_schedules_20261005"
FOLLOW = DATA / "cfr_plus_18_root_o4_followup_20261003"

NEURAL = [
    ("C: neural regrets, K ramp, 8M, O4", "#2563eb", ABL / "C" / "evaluations_o4.jsonl"),
    ("O: C + exact call averaging", "#059669", ABL / "O" / "evaluations_o4.jsonl"),
    ("P: C + rebalanced roots (0.6K / 3K)", "#9333ea", ABL / "P" / "evaluations_o4.jsonl"),
    ("O_sqrt: O + regret lr ~ t^-1/2", "#0891B2", SCH / "O_sqrt" / "evaluations_o4.jsonl"),
    ("O_inverse: O + regret lr ~ 1/t", "#d97706", SCH / "O_inverse" / "evaluations_o4.jsonl"),
]


def read(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def ramp_roots():
    totals, total = [0], 0
    for t in range(1, 20_001):
        k = 512 + (16_384 - 512) * t / 20_000
        total += max(64, round(k / 64) * 64)
        totals.append(total)
    return totals


def main() -> None:
    cum = ramp_roots()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.4), layout="constrained")
    ax = axes[0]
    for label, color, path in NEURAL:
        rows = sorted((r["iteration"], r["exploitability"]) for r in read(path))
        ax.plot([cum[i] for i, _ in rows], [e for _, e in rows], color=color, linewidth=1.6, label=label)
    for label, color, style, path, kind in (
            ("Table, ramp8m (O4)", "#8C564B", "-", FOLLOW / "ramp8m", "o4"),):
        tr = read(path / "training_thinned.jsonl")
        its = [r["iteration"] for r in tr]
        cr = [r["cumulative_roots_per_player"] for r in tr]
        rows = sorted((r["iteration"], r["exploitability"]) for r in read(path / "evaluations.jsonl") if r["policy_kind"] == kind)
        ax.plot([cr[min(bisect.bisect_left(its, i), len(its) - 1)] for i, _ in rows], [e for _, e in rows],
                color=color, linestyle=style, linewidth=1.2, alpha=0.9, label=label)
    table = sorted((r["iteration"], r["exploitability"]) for r in read(DATA / "cfr_plus_18_batched_bridge_controls_20260930" / "exact4096.jsonl") if r.get("exploitability", 0) > 0)
    ax.plot([4096 * i for i, _ in table], [e for _, e in table], color="#6B7280", linestyle=(0, (5, 3)), linewidth=1.2,
            label="Table, K=4,096, exact average")
    ax.set(xscale="log", yscale="log", xlim=(2e6, 3e8), ylim=(5e-4, 2e-2),
           xlabel="Cumulative sampled roots per player (scheduled K; P splits it 0.6K / 3K)",
           ylabel="Exact exploitability of the O4 average (log)")
    ax.set_title("By samples: the 1/t-decay arm is level with the best table run so far", loc="left", color=INK, fontsize=10.5)
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")

    ax = axes[1]
    for label, color, path in NEURAL:
        rows = sorted((r["iteration"], r["p_first"] - V_STAR, r["p_second"] - (1 - V_STAR)) for r in read(path))
        ax.plot([i for i, _, _ in rows], [a for _, a, _ in rows], color=color, linewidth=1.6)
        ax.plot([i for i, _, _ in rows], [b for _, _, b in rows], color=color, linewidth=1.0, linestyle=(0, (2, 2)), alpha=0.8)
    ax.set(yscale="log", xlim=(1000, 20500), ylim=(5e-4, 1e-2), xlabel="CFR+ iteration",
           ylabel="Exploitability contribution (log)")
    ax.set_title("Solid: due to player 2's strategy. Dotted: due to player 1's.", loc="left", color=INK, fontsize=10.5)
    for a in axes:
        a.grid(True, which="both", color=GRID, linewidth=0.7)
        a.set_axisbelow(True)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.suptitle("18 claims, 5 October: what moved the fully neural recipe (seed 17; schedule arms still running)", color=INK)
    fig.savefig(OUT, dpi=150)
    print(OUT)


if __name__ == "__main__":
    main()
