from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FormatStrFormatter


ROOT = Path(__file__).resolve().parents[1]
EVALUATIONS = ROOT / "artifacts/cfr69_lr_screen_eval/depth1_call"
FIGURE = ROOT / "docs/figures/cfr69_suffix_repeat_exploitability_by_iteration.png"


def load_summary(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    source = load_summary(EVALUATIONS / "D8M/00046336i/summary.json")
    suffix_paths = sorted(
        (EVALUATIONS / "S8X2").glob("*/summary.json"),
        key=lambda path: int(path.parent.name[:-1]),
    )
    suffix = [load_summary(path) for path in suffix_paths]
    if not suffix:
        raise SystemExit("No S8X2 evaluation summaries found")

    fig, ax = plt.subplots(figsize=(10.2, 5.8), constrained_layout=True)
    ax.errorbar(
        [source["iteration"]], [source["exploitability_estimate"]],
        yerr=[[source["exploitability_estimate"] - source["low"]],
              [source["high"] - source["exploitability_estimate"]]],
        fmt="D", color="#596579", ecolor="#8792a2", markersize=7,
        capsize=4, linewidth=1.2, label="D8M source checkpoint",
        zorder=3,
    )
    complete = [row for row in suffix if row["games_per_seat"] >= 100_000]
    partial = [row for row in suffix if row["games_per_seat"] < 100_000]
    iterations = [row["iteration"] for row in complete]
    estimates = [row["exploitability_estimate"] for row in complete]
    lower = [row["exploitability_estimate"] - row["low"] for row in complete]
    upper = [row["high"] - row["exploitability_estimate"] for row in complete]
    ax.errorbar(
        iterations, estimates, yerr=[lower, upper], fmt="o-",
        color="#1769aa", ecolor="#78a9cf", markersize=4.4,
        capsize=2.5, linewidth=1.3, elinewidth=0.9,
        label="S8X2: two suffixes per selected claim",
        zorder=2,
    )
    if partial:
        ax.errorbar(
            [row["iteration"] for row in partial],
            [row["exploitability_estimate"] for row in partial],
            yerr=[[row["exploitability_estimate"] - row["low"] for row in partial],
                  [row["high"] - row["exploitability_estimate"] for row in partial]],
            fmt="^", markerfacecolor="white", markeredgecolor="#1769aa",
            color="#1769aa", ecolor="#78a9cf", markersize=6, capsize=3,
            linewidth=1, label="S8X2: evaluation in progress (<100k games/seat)",
            zorder=4,
        )
    ax.axvline(source["iteration"], color="#596579", linestyle="--",
               linewidth=1, alpha=0.65)
    ax.set_yscale("log")
    ax.set_ylim(0.079, 0.094)
    ax.yaxis.set_major_locator(FixedLocator([0.08, 0.082, 0.084, 0.086, 0.088, 0.09, 0.092]))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.set_xlabel("Training iteration")
    ax.set_ylabel("Depth-one CALL exploitability estimate (log scale)")
    ax.set_title("69-claim suffix-repeat fork: evaluation by iteration")
    ax.grid(True, which="major", color="#d9dee7", linewidth=0.8)
    ax.grid(True, which="minor", axis="y", color="#edf0f4", linewidth=0.5)
    ax.legend(frameon=False, loc="upper right")
    ax.text(
        0.01, 0.02,
        "Bars are per-snapshot 95% t intervals; game-index seeded evaluator. "
        "They are not paired intervals between snapshots.",
        transform=ax.transAxes, fontsize=8.5, color="#536171",
    )
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURE, dpi=180, facecolor="white")
    print(f"Wrote {FIGURE.relative_to(ROOT)} using {len(suffix)} S8X2 snapshots")


if __name__ == "__main__":
    main()
