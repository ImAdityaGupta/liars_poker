#!/usr/bin/env python3
"""Plot completed 30-claim Q-baseline evaluations from 10 October 2026."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUTPUT = Path(__file__).resolve().parents[1] / "docs/figures"
RECURSIVE = np.array([
    (30, .0399609065, .0028610055), (60, .0309721308, .0029245314),
    (90, .0268686056, .0029565464), (120, .0240780644, .0030987031),
    (150, .0249951501, .0030629214), (180, .0239909888, .0030889015),
    (210, .0227598374, .0031330254), (240, .0232978790, .0031065392),
    (270, .0232188148, .0031191179), (300, .0227577510, .0030747062),
    (330, .0224570866, .0031185358), (360, .0221122294, .0030930948),
    (390, .0216758546, .0031082584), (420, .0216855915, .0030733618),
    (450, .0202000598, .0030653823), (480, .0208574507, .0030563766),
    (510, .0201408379, .0030801417), (540, .0196272765, .0031057551),
])
OWN = np.array([
    (60, .0314392279, .0029737653), (90, .0286107762, .0029450225),
    (120, .0276840237, .0029871985),
])
C0 = np.array([
    (60, .037086, .003012), (90, .030818, .002955),
    (120, .029573, .003028),
])
CQ = np.array([
    (60, .036301, .002993), (90, .032087, .003071),
    (120, .031091, .003074),
])
PAIRED = {
    "CQ − C0 (30m shared prefix)": (
        np.array([-.000785, .001269, .001518]),
        np.array([[-.003173, -.001472, -.001490], [.001603, .004010, .004526]]),
        "#ad622a", "o",
    ),
    "Recursive − own-Q (5m shared prefix)": (
        np.array([-.000467, -.001742, -.003606]),
        np.array([[-.003537, -.004692, -.006657], [.002603, .001208, -.000554]]),
        "#205d9b", "s",
    ),
}


def plot() -> None:
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False})
    figure, (curve, differences) = plt.subplots(1, 2, figsize=(14, 5.2))
    for rows, label, color, linestyle, marker in (
        (C0, "C0: zero Q", "#9b4a29", "--", "o"),
        (CQ, "CQ: own Q", "#de8e33", "--", "o"),
        (OWN, "Own-only Q", "#39888a", "-", "s"),
        (RECURSIVE, "Recursive Q", "#205d9b", "-", "s"),
    ):
        curve.plot(rows[:, 0], rows[:, 1], color=color, linestyle=linestyle,
                   marker=marker, markersize=4, label=label)
        if label == "Recursive Q":
            curve.fill_between(rows[:, 0], rows[:, 1] - rows[:, 2],
                               rows[:, 1] + rows[:, 2], color=color, alpha=.13)
        else:
            curve.errorbar(rows[:, 0], rows[:, 1], yerr=rows[:, 2], fmt="none",
                           ecolor=color, capsize=2, alpha=.55)
    curve.set(xlabel="Measured CFR+ training minutes",
              ylabel="Depth-2 discovered exploitability (log scale)",
              title="Policy quality: two separate fork experiments", yscale="log",
              xlim=(20, 555), ylim=(.014, .052))
    curve.grid(alpha=.25)
    curve.legend(fontsize=9)

    times = np.array([60, 90, 120])
    for label, (means, limits, color, marker) in PAIRED.items():
        errors = np.vstack((means - limits[0], limits[1] - means))
        differences.errorbar(times, means, yerr=errors, color=color,
                             marker=marker, capsize=4, linewidth=2, label=label)
    differences.axhline(0, color="#555", linewidth=1)
    differences.set(xlabel="Measured CFR+ training minutes",
                    ylabel="Paired score difference (95% interval)",
                    title="Matched-shard comparisons; lower favors Q",
                    xlim=(51, 129), xticks=times)
    differences.grid(alpha=.25)
    differences.legend(fontsize=9, loc="upper left")
    figure.suptitle("30-claim Q baselines — depth-2 evaluator, 90 shards per snapshot")
    figure.text(.5, .005, "C0/CQ and own/recursive have different shared prefixes. "
                "Intervals show Monte Carlo scoring uncertainty, not BR approximation error.",
                ha="center", fontsize=9)
    figure.tight_layout(rect=(0, .035, 1, .94))
    figure.savefig(OUTPUT / "experiment_cfr_plus_30_recursive_q_results.png", dpi=170)
    plt.close(figure)


if __name__ == "__main__":
    plot()
