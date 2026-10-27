"""Compare B, P22, and two nested opening/response snapshots (default M01 and M02)."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.core import possible_starting_hands
from liars_poker.serialization import load_policy
from scripts.benchmark_cfr69_opening_rollouts import deal_distribution

COLORS = {"B": "#68788b", "P22→B": "#087f8c", "M01": "#d87546", "M02": "#563aa2", "M07": "#c43c6b", "M08": "#2a9d55",
          "M10": "#2456c7", "mu02": "#e8590c"}
FAMILY_COLORS = {"RankHigh": "#7a8fa4", "Pair": "#148a8a",
                 "TwoPair": "#5b70b4", "Trips": "#ba7b36",
                 "FullHouse": "#9b527e", "Quads": "#73519f"}
SHORT_NAMES = {"RankHigh": "High", "Pair": "Pair", "TwoPair": "Two pair",
               "Trips": "Trips", "FullHouse": "Full house", "Quads": "Quads"}


@torch.inference_mode()
def policy_rows(policy, actor: int, hand_features: np.ndarray,
                histories: np.ndarray, batch: int = 8192) -> np.ndarray:
    """Get B or J probabilities at public histories for all hand types."""
    k = len(policy.rules.claims)
    n = len(hand_features)
    model = policy.model_p1 if actor == 0 else policy.model_p2
    model.eval()
    result = np.empty((len(histories), n, k + 1), dtype=np.float32)
    for start in range(0, len(histories), max(1, batch // n)):
        stop = min(start + max(1, batch // n), len(histories))
        hist = np.zeros((stop - start, k), dtype=np.float32)
        for row, claims in enumerate(histories[start:stop]):
            hist[row, np.asarray(claims, dtype=np.int64)] = 1.0
        x = np.concatenate((np.broadcast_to(hand_features[None],
                              (stop-start, n, hand_features.shape[1])),
                            np.broadcast_to(hist[:, None], (stop-start, n, k))), axis=2)
        logits = model(torch.from_numpy(x.reshape(-1, x.shape[-1]))).reshape(stop-start, n, k+1)
        if histories.shape[1] == 0:
            logits[:, :, 0] = -torch.inf
        else:
            for row, claims in enumerate(histories[start:stop]):
                logits[row, :, 1: int(claims[-1]) + 2] = -torch.inf
        result[start:stop] = torch.softmax(logits, dim=-1).numpy()
    return result


def claim_short(rules, idx: int) -> str:
    """Card-style claim name: 5h (high 5), 55, 6655, 555, 55566 (fives full of sixes), 5555."""
    kind, rank = rules.claims[idx]
    if kind == "RankHigh":
        return f"{rank}h"
    if kind == "TwoPair":
        low, high = rules.two_pair_ranks[rank]
        return f"{high}{high}{low}{low}"
    if kind == "FullHouse":
        trip, pair = rules.full_house_ranks[rank]
        return f"{trip}{trip}{trip}{pair}{pair}"
    return str(rank) * {"Pair": 2, "Trips": 3, "Quads": 4}[kind]


def family_blocks(claims: list[tuple[str, int]]) -> list[tuple[str, int, int]]:
    blocks = []
    start = 0
    for i in range(1, len(claims) + 1):
        if i == len(claims) or claims[i][0] != claims[start][0]:
            blocks.append((claims[start][0], start, i))
            start = i
    return blocks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--p22", type=Path, required=True)
    parser.add_argument("--m01", type=Path, required=True)
    parser.add_argument("--m02", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--names", default="M01,M02", help="labels for --m01 and --m02")
    parser.add_argument("--tag", default="m02", help="output file tag")
    args = parser.parse_args()
    name1, name2 = args.names.split(",")
    n1, n2 = name1.lower(), name2.lower()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    b, spec = load_policy(str(args.blueprint))
    hands = possible_starting_hands(spec)
    counts = b.encoder.encode_hands(hands, ())[:, :spec.ranks].astype(np.float32)
    k = len(b.rules.claims)
    first = np.arange(k, dtype=np.uint8)[:, None]
    opener = policy_rows(b, 0, counts, np.empty((1, 0), dtype=np.uint8))[0, :, 1:]
    openings = {"B": opener, "P22→B": np.load(args.p22),
                name1: np.load(args.m01 / "opening.npy"),
                name2: np.load(args.m02 / "opening.npy")}
    response1 = np.load(args.m01 / "response.npy", mmap_mode="r")
    response2 = np.load(args.m02 / "response.npy", mmap_mode="r")
    if response1.shape != response2.shape or response1.shape != (k*(k-1)//2, len(hands), k+1):
        raise ValueError("Response arrays are not aligned")
    pairs, prob = deal_distribution(spec, hands)
    deal = np.zeros((len(hands), len(hands)), dtype=np.float64)
    deal[pairs[:, 0], pairs[:, 1]] = prob
    p1_prior = deal.sum(axis=1)
    p2_first = policy_rows(b, 1, counts, first)
    roots = list(combinations(range(k), 2))
    blocks = family_blocks(b.rules.claims)

    marginal = {name: (p1_prior[:, None] * arr).sum(axis=0)
                for name, arr in openings.items()}
    block_shares = {name: [float(values[lo:hi].sum()) for _, lo, hi in blocks]
                    for name, values in marginal.items()}
    family_at = {i: kind for kind, lo, hi in blocks for i in range(lo, hi)}

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "figure.facecolor": "white",
                         "axes.facecolor": "white", "savefig.facecolor": "white"})
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(14, 8.4),
                                    gridspec_kw={"height_ratios": [1.05, 1.25]})
    x = np.arange(len(blocks))
    width = .18
    for offset, (name, shares) in enumerate(block_shares.items()):
        ax0.bar(x + (offset-1.5)*width, np.asarray(shares)*100, width=.17,
                color=COLORS[name], label=name)
    ax0.set_xticks(x, [SHORT_NAMES.get(kind, kind) for kind, _, _ in blocks])
    ax0.set_ylabel("Opening probability (%)")
    ax0.set_title("Where P1 opens: claim-family mass")
    ax0.grid(axis="y", alpha=.15)
    ax0.set_axisbelow(True)
    ax0.legend(ncol=4, frameon=False, loc="upper right")
    for j, (kind, lo, hi) in enumerate(blocks):
        ax1.axvspan(lo-.5, hi-.5, color=FAMILY_COLORS[kind], alpha=.055)
        if j:
            ax1.axvline(lo-.5, color="#aab3be", linewidth=.8, linestyle="--")
        ax1.text((lo+hi-1)/2, 1.02, SHORT_NAMES.get(kind, kind), ha="center",
                 va="bottom", fontsize=8.5, color="#4b5a6b",
                 transform=ax1.get_xaxis_transform())
    for name, values in marginal.items():
        ax1.plot(np.arange(k), values*100, color=COLORS[name], linewidth=2.1,
                 alpha=.9, label=name)
    ax1.set_xlim(-.5, k-.5)
    ax1.set_ylim(bottom=0)
    # Name every claim up to trips (where the opening mass is), then each family's ends.
    shown_ticks = list(range(33)) + [33, 62, 63, 68]
    ax1.set_xticks(shown_ticks, [claim_short(b.rules, i) for i in shown_ticks],
                   rotation=90, fontsize=7.5)
    ax1.set_xlabel("Opening claim  (5h = high 5, 55 = pair of 5s, 6655 = two pair, 555 = trips, "
                   "55566 = full house, 5555 = quads)")
    ax1.set_ylabel("Opening probability (%)")
    ax1.set_title("Exact claim probabilities", pad=27)
    ax1.grid(axis="y", alpha=.15)
    fig.suptitle("69-claim opening policies  ·  exact deal-weighted marginals",
                 x=.05, ha="left", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, .96], h_pad=3)
    fig.savefig(args.output / f"cfr69_nested_{args.tag}_opening_comparison.png", dpi=190)
    plt.close(fig)

    root_rows = []
    for index, (c, r) in enumerate(roots):
        hand_weight = openings[name2][:, c] * (deal @ p2_first[c, :, r+1])
        reach = float(hand_weight.sum())
        if reach <= 0:
            continue
        delta = np.asarray(response2[index], dtype=np.float32) - np.asarray(response1[index], dtype=np.float32)
        tv_hand = np.abs(delta).sum(axis=1) / 2
        mean_tv = float(hand_weight @ tv_hand / reach)
        mean_call_diff = float(hand_weight @ delta[:, 0] / reach)
        root_rows.append({"c": c, "r": r, "family": family_at[r],
                          "reach": reach, "conditional_tv": mean_tv,
                          "weighted_impact": reach*mean_tv,
                          "call_change": mean_call_diff, "index": index,
                          "hand_weight": hand_weight})
    by_impact = sorted(root_rows, key=lambda row: row["weighted_impact"], reverse=True)
    top = by_impact[:14]
    first_response_probability = sum(row["reach"] for row in root_rows)
    total_impact = sum(row["weighted_impact"] for row in root_rows)
    labels = [f"{claim_short(b.rules, row['c'])} → {claim_short(b.rules, row['r'])}" for row in top]
    plot_rows = list(reversed(top))
    plot_labels = list(reversed(labels))
    y = np.arange(len(plot_rows))
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(15.5, 7.6),
                                    gridspec_kw={"width_ratios": [1.1, 1]})
    ax0.barh(y, [row["weighted_impact"]*100 for row in plot_rows],
             color=[FAMILY_COLORS[row["family"]] for row in plot_rows], height=.7)
    ax0.set_yticks(y, plot_labels)
    ax0.set_xlabel("Reach × policy TV  (percentage points)")
    ax0.set_title(f"Roots contributing most to the {name1} → {name2} change")
    ax0.grid(axis="x", alpha=.15)
    ax0.set_axisbelow(True)
    for i, row in enumerate(plot_rows):
        ax0.text(row["weighted_impact"]*100 + .002, i,
                 f"{row['reach']*100:.2f}% reach", va="center", fontsize=8,
                 color="#506070")
    max_impact = max(row["weighted_impact"] for row in plot_rows)*100
    ax0.set_xlim(0, max_impact*1.32)
    action_changes = []
    for row in plot_rows:
        weights = row["hand_weight"] / row["reach"]
        delta = np.asarray(response2[row["index"]], dtype=np.float32) - np.asarray(
            response1[row["index"]], dtype=np.float32)
        action_changes.append((weights @ delta)*100)
    change_matrix = np.stack(action_changes)
    vmax = max(1.0, float(np.quantile(np.abs(change_matrix), .99)))
    shown = ax1.imshow(change_matrix, aspect="auto", cmap="RdBu", origin="lower",
                       vmin=-vmax, vmax=vmax, interpolation="nearest")
    ax1.set_yticks(y, plot_labels)
    # Columns are Call then claims 0..68; tick the last claim of each family.
    ends = [hi - 1 for _, _, hi in blocks]
    ax1.set_xticks([0] + [i + 1 for i in ends], ["Call"] + [claim_short(b.rules, i) for i in ends],
                   fontsize=8.5)
    ax1.set_xlabel("P1 response  (5h = high 5, 55 = pair, 6655 = two pair, 555 = trips, 55566 = full house)")
    ax1.set_title(f"{name2} minus {name1} action probability", pad=27)
    for kind, lo, hi in blocks:
        if lo:
            ax1.axvline(lo+.5, color="#4b5563", linewidth=.65, alpha=.6)
        ax1.text((lo+hi+1)/2, 1.01, SHORT_NAMES.get(kind, kind), ha="center", va="bottom",
                 fontsize=8, color="#4b5a6b", transform=ax1.get_xaxis_transform())
    cb = fig.colorbar(shown, ax=ax1, fraction=.045, pad=.018)
    cb.set_label("Change (percentage points)")
    fig.suptitle("First P1 response against B  ·  exact deal and B-reply weighting",
                 x=.04, ha="left", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, .96], w_pad=4)
    fig.savefig(args.output / f"cfr69_nested_{args.tag}_response_changes.png", dpi=190)
    plt.close(fig)

    summary = {"opening_block_shares": block_shares,
               f"opening_tv_{n2}_vs_{n1}_deal_weighted": float(
                   p1_prior @ (np.abs(openings[name2]-openings[name1]).sum(axis=1)/2)),
               f"opening_tv_{n2}_vs_p22_deal_weighted": float(
                   p1_prior @ (np.abs(openings[name2]-openings["P22→B"]).sum(axis=1)/2)),
               f"opening_tv_{n2}_vs_b_deal_weighted": float(
                   p1_prior @ (np.abs(openings[name2]-openings["B"]).sum(axis=1)/2)),
               "p1_first_response_probability_vs_b": first_response_probability,
               f"response_change_reach_weighted_impact_{n1}_to_{n2}": total_impact,
               "response_change_tv_given_response": total_impact/first_response_probability,
               "top_roots": [{key: value for key, value in row.items()
                              if key not in ("hand_weight", "index")} for row in top]}
    (args.output / f"cfr69_nested_{args.tag}_policy_comparison.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "top_roots"},
                     indent=2))


if __name__ == "__main__":
    main()
