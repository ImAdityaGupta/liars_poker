#!/usr/bin/env python3
"""Summarize independently scheduled frozen O4 fits against their shared control."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_cfr69_average_weight_study import atomic_json, interval, score_rows, utc


def summarize(sweep: Path, reference: Path, games: int) -> dict:
    control = score_rows(reference / "evaluations/W/05000/games.jsonl")
    control = {index: row for index, row in control.items() if index < games}
    if len(control) != games:
        raise ValueError(f"Control has {len(control)} of {games} requested games")
    scores = []
    for peak in (1000, 300, 100):
        for steps in (1000, 2000, 5000):
            name = f"p{peak:04d}_s{steps:04d}"
            rows = (control if name == "p1000_s5000" else
                    score_rows(sweep / name / "evaluations/W" / f"{steps:05d}" / "games.jsonl"))
            common = sorted(control.keys() & rows.keys())
            if not common:
                continue
            candidate = np.array([[rows[index]["first"], rows[index]["second"]]
                                  for index in common])
            baseline = np.array([[control[index]["first"], control[index]["second"]]
                                 for index in common])
            scores.append({"arm": name, "peak_lr": peak * 1e-6, "steps": steps,
                           "score": interval(candidate),
                           "paired_difference": interval(candidate - baseline, subtract_one=False)})
    result = {"reference": "p1000_s5000", "games_per_seat_target": games,
              "scores": scores, "updated_utc": utc()}
    atomic_json(sweep / "results.json", result)
    return result


def plot(sweep: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    result = json.loads((sweep / "results.json").read_text(encoding="utf-8"))
    colors = {1000: "#1678ad", 300: "#d45d00", 100: "#129272"}
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for peak in (1000, 300, 100):
        rows = sorted((row for row in result["scores"]
                       if round(row["peak_lr"] * 1e6) == peak), key=lambda row: row["steps"])
        if not rows:
            continue
        steps = [row["steps"] for row in rows]
        scores = [row["score"]["mean"] for row in rows]
        lower = [score - row["score"]["low"] for score, row in zip(scores, rows)]
        upper = [row["score"]["high"] - score for score, row in zip(scores, rows)]
        label = f"peak {peak * 1e-6:g}"
        axes[0].errorbar(steps, scores, yerr=[lower, upper], marker="o",
                         capsize=3, label=label, color=colors[peak])
        differences = [row["paired_difference"]["mean"] for row in rows]
        lower = [difference - row["paired_difference"]["low"]
                 for difference, row in zip(differences, rows)]
        upper = [row["paired_difference"]["high"] - difference
                 for difference, row in zip(differences, rows)]
        axes[1].errorbar(steps, differences, yerr=[lower, upper], marker="o",
                         capsize=3, label=label, color=colors[peak])
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Depth-one CALL discovered exploitability")
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_ylabel("Paired difference from 5k / 1e-3; lower is better")
    for axis in axes:
        axis.set_xlabel("Independent O4 fit steps per player")
        axis.set_xticks((1000, 2000, 5000))
        axis.grid(alpha=0.2)
        axis.legend(title="Cosine schedule")
    figure.savefig(sweep / "schedule_comparison.png", dpi=170)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--games", type=int, default=20_000)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if args.plot_only:
        plot(args.sweep)
        return
    if args.games < 2:
        parser.error("--games must be at least 2")
    print(json.dumps(summarize(args.sweep, args.reference, args.games), indent=2), flush=True)


if __name__ == "__main__":
    main()
