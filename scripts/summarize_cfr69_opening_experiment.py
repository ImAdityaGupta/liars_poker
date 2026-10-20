"""Summarize paired opening-policy scores and draw opening-block diagnostics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BLOCKS = ((0, 6, "Rank high"), (6, 12, "Pair"),
          (12, 27, "Two pair"), (27, 33, "Trips"),
          (33, 63, "Full house"), (63, 69, "Quads"))


def paired(x):
    x = np.asarray(x, dtype=np.float64)
    mean = float(x.mean())
    se = float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0
    return {"mean": mean, "ci95": [mean - 1.96 * se, mean + 1.96 * se],
            "count": len(x)}


def summarize(args):
    status = json.loads((args.evaluation / "status.json").read_text(encoding="utf-8"))
    count = status["completed_games"]
    if count != status["games"]:
        raise ValueError(f"Evaluation incomplete: {count}/{status['games']}")
    names = status["arms"]
    scores = np.asarray(np.load(args.evaluation / "scores.npy")[:count], dtype=np.float64)
    openings = np.asarray(np.load(args.evaluation / "openings.npy")[:count])
    hands = np.asarray(np.load(args.evaluation / "hands.npy")[:count])
    policies = np.load(args.policies)
    hand_weights = np.bincount(hands[:, 0], minlength=126) / count
    result = {"evaluation": str(args.evaluation), "seed": status["seed"],
              "games": count, "baseline_first_seat_win_rate": float(scores[:, 0].mean()),
              "arms": {}, "blocks": []}
    for col, name in enumerate(names):
        row = np.asarray(policies[name], dtype=np.float64)
        action_mass = (hand_weights[:, None] * row).sum(axis=0)
        change = openings[:, col] != openings[:, 0]
        result["arms"][name] = {
            "win_rate": float(scores[:, col].mean()),
            "paired_delta_vs_B": paired(scores[:, col] - scores[:, 0]),
            "sampled_opening_change_vs_B": float(change.mean()),
            "opening_total_variation_vs_B": float(
                0.5 * np.sum(hand_weights[:, None] *
                             np.abs(row - np.asarray(policies["B"])))),
            "opening_mass_by_block": [float(action_mass[lo:hi].sum())
                                      for lo, hi, _ in BLOCKS],
        }
    if "S" in names and "M2000" in names:
        result["paired_M_minus_S"] = paired(scores[:, names.index("M2000")] -
                                             scores[:, names.index("S")])
    for lo, hi, label in BLOCKS:
        selection = (openings[:, 0] >= lo) & (openings[:, 0] < hi)
        block = {"label": label, "claim_ids": [lo, hi - 1],
                 "blueprint_opening_count": int(selection.sum()), "arms": {}}
        if selection.any():
            for col, name in enumerate(names[1:], 1):
                block["arms"][name] = paired((scores[:, col] - scores[:, 0])[selection])
        result["blocks"].append(block)
    if args.values is not None and args.model is not None:
        observed = np.load(args.values / "values.npy", mmap_mode="r")
        opponents = np.load(args.values / "opponent_hands.npy", mmap_mode="r")
        predictions = np.load(args.model / "predicted_values.npy", mmap_mode="r")
        fit = json.loads((args.model / "summary.json").read_text(encoding="utf-8"))
        first = fit["train_replicates"]
        result["leaf_fit"] = {"heldout_replicates_per_hand": observed.shape[1] - first,
                              "overall_mse": fit["best_val_mse"], "by_block": []}
        for lo, hi, label in BLOCKS:
            squared = np.zeros(3, dtype=np.float64)
            bias = np.zeros(3, dtype=np.float64)
            samples = 0
            for h0 in range(observed.shape[0]):
                for rep in range(first, observed.shape[1]):
                    h1 = int(opponents[h0, rep])
                    error = (np.asarray(predictions[lo:hi, h0, h1, :]) -
                             np.asarray(observed[h0, rep, lo:hi, :]))
                    squared += np.square(error).sum(axis=0)
                    bias += error.sum(axis=0)
                    samples += hi - lo
            result["leaf_fit"]["by_block"].append({
                "label": label, "claim_ids": [lo, hi - 1],
                "mse_by_option": (squared / samples).tolist(),
                "mean_prediction_error_by_option": (bias / samples).tolist(),
            })
    result["other_tests"] = {}
    for label, path in (("snapshot_self_play", args.self_status),
                        ("depth1_original", args.depth1_status),
                        ("depth1_immediate_call", args.call_depth1_status),
                        ("j_immediate_call", args.call_j_status)):
        if path is None:
            continue
        extra = json.loads(path.read_text(encoding="utf-8"))
        result["other_tests"][label] = extra.get("result", extra)
    args.data.parent.mkdir(parents=True, exist_ok=True)
    args.data.write_text(json.dumps(result, indent=2), encoding="utf-8")

    colors = ["#527da4", "#d7903c", "#8a68ae", "#58a38a", "#cd667a", "#849557"]
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 8.7),
                             gridspec_kw={"height_ratios": [1.35, 1.0]})
    x = np.arange(len(BLOCKS))
    width = 0.78 / len(names)
    for col, name in enumerate(names):
        heights = result["arms"][name]["opening_mass_by_block"]
        axes[0].bar(x + (col - (len(names) - 1) / 2) * width, heights,
                    width=width, color=colors[col], label=name)
    axes[0].set_xticks(x, [label for _, _, label in BLOCKS])
    axes[0].set_ylabel("Opening probability")
    axes[0].set_ylim(bottom=0)
    axes[0].legend(ncol=min(len(names), 4), frameon=False)
    axes[0].set_title("Where each first-seat policy opens")

    eval_names = names[1:]
    deltas = [result["arms"][name]["paired_delta_vs_B"] for name in eval_names]
    y = np.arange(len(eval_names))
    points = 100 * np.asarray([d["mean"] for d in deltas])
    low = 100 * np.asarray([d["ci95"][0] for d in deltas])
    high = 100 * np.asarray([d["ci95"][1] for d in deltas])
    axes[1].barh(y, points, color=colors[1:len(names)])
    axes[1].errorbar(points, y, xerr=[points - low, high - points],
                     fmt="none", ecolor="#242424", capsize=4)
    axes[1].axvline(0, color="#333333", lw=1)
    axes[1].set_yticks(y, eval_names)
    axes[1].set_xlabel("Paired win-rate change vs B (percentage points)")
    axes[1].set_title(f"Complete games vs J, candidate first seat (n={count:,})")
    axes[1].invert_yaxis()
    fig.tight_layout(h_pad=2.4)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=180)
    print(json.dumps({"data": str(args.data), "figure": str(args.figure),
                      "scores": {name: result["arms"][name]["paired_delta_vs_B"]
                                 for name in names}}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--policies", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    parser.add_argument("--values", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--self-status", type=Path)
    parser.add_argument("--depth1-status", type=Path)
    parser.add_argument("--call-depth1-status", type=Path)
    parser.add_argument("--call-j-status", type=Path)
    summarize(parser.parse_args())


if __name__ == "__main__":
    main()
