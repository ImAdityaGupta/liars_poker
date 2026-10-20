"""Plot held-out changes in the 69-claim frozen regret-fitting audit."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


VARIANTS = {
    "production": ("120 × 4,096", "#2675b8"),
    "more_steps": ("480 × 4,096", "#c35a2d"),
    "larger_batch": ("120 × 16,384", "#208b71"),
}


def load_rows(paths):
    for path in paths:
        with path.open(encoding="utf-8") as source:
            for line in source:
                yield path.parent.name, json.loads(line)


def plot(rows, output: Path, metric: str) -> None:
    grouped = defaultdict(list)
    baselines = {}
    for replicate, row in rows:
        key = (replicate, row["context"], row["player"])
        if row["variant"] == "old":
            baselines[key] = row["held_out"][metric]
        else:
            grouped[(row["context"], row["player"], row["variant"], row["step"])].append(
                (replicate, row["held_out"][metric])
            )

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.8), sharex=True, layout="constrained")
    for row_index, context in enumerate(("early", "late")):
        for player in (0, 1):
            axis = axes[row_index, player]
            axis.axhline(0, color="#555555", linewidth=1, linestyle="--")
            for variant, (label, color) in VARIANTS.items():
                steps = sorted(step for candidate_context, candidate_player, candidate_variant, step in grouped
                               if (candidate_context, candidate_player, candidate_variant)
                               == (context, player, variant))
                means = []
                for step in steps:
                    changes = []
                    for replicate, value in grouped[(context, player, variant, step)]:
                        old = baselines[(replicate, context, player)]
                        change = 100 * (value / old - 1) if metric == "mse" else 1000 * (value - old)
                        changes.append(change)
                        axis.scatter(step, change, color=color, alpha=0.35, s=18, zorder=3)
                    means.append(sum(changes) / len(changes))
                axis.plot(steps, means, marker="o", color=color, label=label, linewidth=1.6)
            axis.set_title(f"{context.capitalize()} · player {player + 1}")
            axis.set_xscale("symlog", linthresh=24)
            axis.set_xticks([24, 60, 120, 480], labels=["24", "60", "120", "480"])
            axis.grid(alpha=0.2)
            if player == 0:
                axis.set_ylabel("Held-out MSE change (%)" if metric == "mse"
                                else "Held-out policy-TV change (×10⁻³)")
            if row_index == 1:
                axis.set_xlabel("Optimizer steps")
    axes[0, 1].legend(frameon=False, loc="upper left", fontsize=9)
    fig.suptitle("Frozen regret fit: change from each checkpoint’s old network\n"
                 "Positive values mean a worse fit to independent sampled targets", fontsize=12)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--output-prefix", type=Path, required=True)
    args = parser.parse_args()
    rows = list(load_rows(args.inputs))
    for metric in ("mse", "policy_tv"):
        plot(rows, args.output_prefix.with_name(args.output_prefix.name + f"_{metric}.png"), metric)


if __name__ == "__main__":
    main()
