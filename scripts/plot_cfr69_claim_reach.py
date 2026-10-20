"""Plot the weighted claim-ending and late-decision experiment results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LABELS = {"blueprint_self": "Blueprint vs itself",
          "responder_first": "Responder first",
          "responder_second": "Responder second"}
COLORS = {"blueprint_self": "#3679a8",
          "responder_first": "#ce6546",
          "responder_second": "#599866"}
KIND_LABELS = {"RankHigh": "Rank high", "Pair": "Pair", "TwoPair": "Two pair",
               "Trips": "Trips", "FullHouse": "Full house", "Quads": "Quads"}


def claim_blocks(result, claim_count):
    """Read kind boundaries from the saved policy metadata used by this run."""
    policy_path = Path(result["policy"])
    if not policy_path.is_absolute():
        policy_path = Path(__file__).resolve().parents[1] / policy_path
    metadata_path = policy_path / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    spec = metadata["spec"]
    ranks = int(spec["ranks"])
    lengths = {"RankHigh": ranks, "Pair": ranks,
               "TwoPair": ranks * (ranks - 1) // 2, "Trips": ranks,
               "FullHouse": ranks * (ranks - 1), "Quads": ranks}
    blocks = []
    start = 0
    for kind in spec["claim_kinds"]:
        length = lengths[kind]
        blocks.append((start, start + length - 1, KIND_LABELS[kind]))
        start += length
    if start != claim_count:
        raise ValueError(f"Policy claim categories total {start}, expected {claim_count}")
    return blocks


def draw(source: Path, destination: Path):
    result = json.loads(source.read_text(encoding="utf-8"))
    scenarios = result["scenarios"]
    cutoff = result["cutoff"]
    claims = np.arange(len(next(iter(scenarios.values()))["terminal_claim"]["mean"]))
    blocks = claim_blocks(result, len(claims))
    fig, axes = plt.subplots(3, 1, figsize=(14, 12),
                             gridspec_kw={"height_ratios": [2, 1.4, 1.6]})
    width = 0.25
    offsets = (-width, 0.0, width)
    for name, data in scenarios.items():
        end = np.asarray(data["terminal_claim"]["mean"])
        reach = np.asarray(data["reach_claim_or_higher"]["mean"])
        eligible = np.asarray(data["first_blueprint_decision_at_or_above_cutoff"]["mean"])
        if name == "blueprint_self":
            eligible = eligible.mean(axis=0)
        else:
            eligible = eligible[1 if name == "responder_first" else 0]
        color = COLORS[name]
        scenario_index = tuple(scenarios).index(name)
        axes[0].bar(claims + offsets[scenario_index], end, width=width,
                    color=color, alpha=0.88, label=LABELS[name], linewidth=0)
        axes[1].plot(claims, np.maximum(reach, 1e-8), color=color, linewidth=1.9)
        axes[2].bar(claims + offsets[scenario_index], eligible, width=width,
                    color=color, alpha=0.88, linewidth=0,
                    label=f"{LABELS[name]}: {eligible.sum():.2%} eligible")
    # Give each hand class a lightly tinted band, plus a strong boundary line.
    # Repeating the boundaries on every panel makes the block structure legible
    # even in the zoomed late-claim panel.
    band_colors = ("#f3f6fa", "#ffffff")
    for ax in axes:
        for index, (first, last, label) in enumerate(blocks):
            ax.axvspan(first - 0.5, last + 0.5, color=band_colors[index % 2],
                       zorder=0)
            if index:
                ax.axvline(first - 0.5, color="#59636e", linewidth=1.15,
                           alpha=0.9, zorder=2)
    axes[0].set_ylabel("Probability game ends\nafter this claim")
    axes[1].set_ylabel("Probability a claim\nthis high is reached")
    axes[1].set_yscale("log")
    axes[2].set_ylabel("First eligible blueprint\ndecision probability")
    axes[2].set_xlabel("Claim index, 0–68")
    axes[0].set_xlabel("Claim index, 0–68")
    axes[1].set_xlabel("Claim index, 0–68")
    # The bottom panel's legend names all matchup colors, so leave the top
    # panel's upper edge free for the category labels.
    axes[2].legend(loc="upper left", frameon=False)
    for ax in axes:
        ax.axvline(cutoff, color="#555555", linestyle="--", linewidth=1)
        ax.grid(axis="y", alpha=0.2)
        ax.set_xlim(-0.75, 68.75)
    axes[2].set_xlim(max(0, cutoff - 5) - 0.75, 68.75)
    axes[2].set_ylim(bottom=0)
    top_label_y = axes[0].get_ylim()[1] * 0.965
    for first, last, label in blocks:
        axes[0].text((first + last) / 2, top_label_y, label,
                     ha="center", va="top", fontsize=8.5, fontweight="semibold",
                     color="#35404a")
    late_label_y = axes[2].get_ylim()[1] * 0.95
    for first, last, label in blocks:
        visible_first = max(first, cutoff - 5)
        visible_last = last
        if visible_first <= visible_last:
            axes[2].text((visible_first + visible_last) / 2, late_label_y, label,
                         ha="center", va="top", fontsize=8, fontweight="semibold",
                         color="#35404a")
    axes[0].set_xticks(np.arange(0, 69, 5))
    axes[1].set_xticks(np.arange(0, 69, 5))
    axes[2].set_xticks(np.arange(max(0, cutoff - 5), 69, 2))
    fig.suptitle(f"69-claim game: where play ends and where late resolving can act\n"
                 f"{result['games_per_scenario']:,} weighted trajectories per matchup",
                 fontsize=15)
    fig.text(0.5, 0.005, "In self-play, late-decision probability is averaged over the two blueprint seats.",
             ha="center", fontsize=9, color="#555555")
    fig.tight_layout()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    draw(args.source, args.destination)


if __name__ == "__main__":
    main()
