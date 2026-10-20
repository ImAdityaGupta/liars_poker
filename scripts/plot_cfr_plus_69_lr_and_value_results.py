from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs/figures"
DATA = ROOT / "docs/data"


def main():
    screen = json.loads((ROOT / "artifacts/cfr69_lr_screen_20261013/latest_dashboard.json").read_text(encoding="utf-8-sig"))
    pilot_root = ROOT / "artifacts/cfr69_depth1_value_pilot"
    pilot = json.loads((pilot_root / "summary.json").read_text())
    FIGURES.mkdir(exist_ok=True)
    DATA.mkdir(exist_ok=True)
    colors = {"L1": "#0072B2", "L3": "#D55E00", "L10": "#009E73"}
    labels = {"L1": "L1: 1e-4", "L3": "L3: 3e-4", "L10": "L10: 1e-3"}
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for column, opponent in enumerate(("J", "S")):
        for row, xkey in enumerate(("minutes", "iteration")):
            axis = axes[row, column]
            for arm in colors:
                matches = [entry for entry in screen["matches"] if entry["arm"] == arm]
                horizontal = [int(entry["snapshot"].removesuffix("m")) if xkey == "minutes" else entry["iteration"] for entry in matches]
                estimates = [entry["opponents"][opponent] for entry in matches]
                means = np.array([entry["mean"] * 100 for entry in estimates])
                lower = np.array([entry["low"] * 100 for entry in estimates])
                upper = np.array([entry["high"] * 100 for entry in estimates])
                axis.errorbar(horizontal, means, yerr=np.stack((means - lower, upper - means)),
                              color=colors[arm], label=labels[arm], marker="x", capsize=3)
            axis.axhline(50, color="0.5", linestyle="--", linewidth=1)
            axis.set_title(f"Against {'June 240m (J)' if opponent == 'J' else 'sparse 420m (S)'}")
            axis.set_xlabel("Additional measured training minutes" if row == 0 else "CFR+ iteration (including prefix)")
            axis.set_ylabel("Both-seat mean win probability (%)")
            axis.grid(alpha=0.2)
            axis.legend()
    figure.suptitle("Fixed regret LR screen: O4 policies, 95% match confidence intervals")
    figure.savefig(FIGURES / "cfr69_lr_screen_results.png", dpi=170)
    plt.close(figure)

    arms = ["fitted", "call", "value"]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    means = np.array([pilot["scores"][arm]["exploitability_estimate"] for arm in arms])
    lows = np.array([pilot["scores"][arm]["low"] for arm in arms])
    highs = np.array([pilot["scores"][arm]["high"] for arm in arms])
    names = ["Frozen fitted B", "Depth 1 + CALL", "Depth 1 + learned value"]
    axes[0].errorbar(names, means, yerr=np.stack((means - lows, highs - means)), fmt="x", capsize=6, color="#0072B2")
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Discovered exploitability (log scale)")
    axes[0].set_title("June 240m opponent: 2,000 games/seat")
    seconds = [pilot["timing_s"][arm] / 4000 for arm in arms]
    axes[1].bar(names, seconds, color=["#009E73", "#0072B2", "#D55E00"])
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Scoring seconds per game (log scale)")
    axes[1].set_title("Scoring cost (value fit excluded)")
    for axis in axes:
        axis.tick_params(axis="x", labelrotation=18)
        axis.grid(axis="y", alpha=0.2)
    figure.savefig(FIGURES / "cfr69_depth1_value_results.png", dpi=170)
    plt.close(figure)

    validation = []
    for line in (pilot_root / "run.log").read_text().splitlines():
        match = re.search(r"fit_min=([\d.]+) validation=(.*)", line)
        if match:
            validation.append((float(match[1]), ast.literal_eval(match[2])))
    figure, axis = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for seat, color in enumerate(("#0072B2", "#D55E00")):
        axis.plot([entry[0] for entry in validation], [entry[1][seat]["mse"] for entry in validation],
                  color=color, label=f"Seat {seat + 1}: learned value")
        mean_return = validation[-1][1][seat]["return_mean"]
        axis.axhline(1 - mean_return**2, color=color, linestyle="--", label=f"Seat {seat + 1}: constant validation mean")
    axis.set_xlabel("Value fitting wall minutes")
    axis.set_ylabel("Held-out terminal-return MSE")
    axis.set_title("Learning signal improves, but does not imply stronger search")
    axis.legend(fontsize=8)
    axis.grid(alpha=0.2)
    figure.savefig(FIGURES / "cfr69_depth1_value_validation.png", dpi=170)
    plt.close(figure)

    scores = {arm: [] for arm in arms}
    for line in (pilot_root / "games.jsonl").read_text().splitlines():
        entry = json.loads(line)
        scores[entry["arm"]].append([entry["first"], entry["second"]])
    differences = np.asarray(scores["call"]) - np.asarray(scores["fitted"])
    count = len(differences)
    mean = float(differences.mean(axis=0).sum())
    half = float(t.ppf(0.975, count - 1) * np.sqrt(differences.var(axis=0, ddof=1).sum() / count))
    pilot["call_minus_fitted"] = {"mean": mean, "low": mean - half, "high": mean + half}
    pilot["final_validation"] = validation[-1][1]
    (DATA / "cfr69_lr_screen_results_20261013.json").write_text(json.dumps(screen, indent=2) + "\n")
    (DATA / "cfr69_depth1_value_results_20261013.json").write_text(json.dumps(pilot, indent=2) + "\n")
    print(json.dumps({"call_minus_fitted": pilot["call_minus_fitted"], "final_validation": pilot["final_validation"]}, indent=2))


if __name__ == "__main__":
    main()
