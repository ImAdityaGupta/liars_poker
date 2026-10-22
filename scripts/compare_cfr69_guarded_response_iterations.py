"""Summarize changes between two saved guarded first-response policies."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.serialization import load_policy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--second", type=int, default=2)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--opening", type=Path)
    parser.add_argument("--opponent", type=Path)
    args = parser.parse_args()
    roots = json.loads(args.panel.read_text(encoding="utf-8"))["panels"]["100"]["roots"]
    if any(x is not None for x in (args.base, args.opening, args.opponent)):
        if args.base is None or args.opening is None:
            parser.error("--base and --opening are required together")
        torch.set_num_threads(1)
        base_policy, spec = load_policy(str(args.base))
        base_policy.device = torch.device("cpu")
        base = BatchedLimitedBestResponse(base_policy, depth=1)
        if args.opponent is None:
            opponent = base
        else:
            opponent_policy, other_spec = load_policy(str(args.opponent))
            if other_spec != spec:
                raise ValueError("Opponent game specification differs")
            opponent_policy.device = torch.device("cpu")
            opponent = BatchedLimitedBestResponse(opponent_policy, depth=1)
        opening = np.load(args.opening)
        deal = np.asarray([[adjustment_factor(spec, (), h0) *
                            adjustment_factor(spec, h0, h1)
                            for h1 in base.hands] for h0 in base.hands])
        deal /= deal.sum()
    else:
        base = opponent = opening = deal = None
    rows = []
    by_root = []
    weighted_tv = 0.0
    weighted_call_change = 0.0
    panel_mass = 0.0
    for item in roots:
        c, r = int(item["c"]), int(item["r"])
        directory = args.run_dir / "roots" / f"c{c:02d}_r{r:02d}"
        first = np.load(directory / f"policy_P{args.first:02d}.npy")
        second = np.load(directory / f"policy_P{args.second:02d}.npy")
        tv = 0.5 * np.abs(first - second).sum(axis=1)
        rows.extend(tv.tolist())
        if opponent is not None:
            p2_raise = opponent._probs(1 << c)[:, r + 1]
            hand_mass = (deal * opening[:, c, None] * p2_raise[None, :]).sum(axis=1)
            mass = float(hand_mass.sum())
            panel_mass += mass
            weighted_tv += float(np.dot(hand_mass, tv))
            weighted_call_change += float(np.dot(hand_mass, second[:, 0] - first[:, 0]))
        else:
            mass = None
        by_root.append({"root": [c, r], "mean_tv": float(tv.mean()),
                        "game_mass": mass,
                        "mean_call_change": float((second[:, 0] - first[:, 0]).mean()),
                        "changed_argmax_hands": int(np.count_nonzero(
                            first.argmax(axis=1) != second.argmax(axis=1)))})
    values = np.asarray(rows)
    report = {
        "first": args.first, "second": args.second, "hand_rows": len(values),
        "mean_tv": float(values.mean()), "median_tv": float(np.median(values)),
        "fraction_tv_above_0_01": float(np.mean(values > 0.01)),
        "fraction_tv_above_0_1": float(np.mean(values > 0.1)),
        "fraction_tv_above_0_5": float(np.mean(values > 0.5)),
        "top_roots": sorted(by_root, key=lambda x: x["mean_tv"], reverse=True)[:10],
    }
    if opponent is not None:
        report["weighted"] = {
            "opponent": str(args.opponent or args.base),
            "panel_game_mass": panel_mass,
            "mean_tv_conditional_on_panel": weighted_tv / panel_mass,
            "call_change_per_all_games": weighted_call_change,
            "mean_call_change_conditional_on_panel": weighted_call_change / panel_mass,
            "top_roots_by_contribution": sorted(
                by_root, key=lambda x: x["game_mass"] * x["mean_tv"], reverse=True)[:10],
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
