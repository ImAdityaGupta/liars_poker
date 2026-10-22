"""Audit a saved guarded first-response policy against its finite leaf menu."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.serialization import load_policy
from scripts.run_cfr69_guarded_first_response import (
    B_PATH, PANEL_PATH, P22_PATH, action_columns, action_list, root_outside,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--iteration", type=int, default=1)
    args = parser.parse_args()
    summary = json.loads((args.run / f"iteration_{args.iteration:02d}" /
                          "summary.json").read_text(encoding="utf-8"))
    menu = summary["menu"]
    panel = json.loads(PANEL_PATH.read_text())["panels"]["100"]["roots"]
    opening = np.load(P22_PATH)
    base, spec = load_policy(str(B_PATH))
    br = BatchedLimitedBestResponse(base, depth=1)
    deal = np.array([
        [adjustment_factor(spec, (), h0) * adjustment_factor(spec, h0, h1)
         for h1 in br.hands]
        for h0 in br.hands
    ], dtype=np.float64)
    total_h2 = 0
    violations = 0
    weighted_gap = 0.0
    weighted_mass = 0.0
    worst_gap = -np.inf
    root_max = []
    for item in panel:
        c, r = int(item["c"]), int(item["r"])
        path = args.run / "roots" / f"c{c:02d}_r{r:02d}"
        actions = action_list(r, br.k)
        call = np.empty_like(np.load(path / "column_B.npy", mmap_mode="r"))
        truth = np.stack(br.truth)
        for index, action in enumerate(actions):
            claim = r if index == 0 else action
            call[index] = (np.where(truth[claim], -1.0, 1.0) if index == 0
                           else np.where(truth[claim], 1.0, -1.0))
        values = np.stack([
            call if name == "Call" else
            np.load(path / f"column_{name}.npy", mmap_mode="r")
            for name in menu
        ], axis=-1)
        chance = deal * opening[:, c, None]
        blueprint = np.asarray(br._probs((1 << c) | (1 << r))[:, action_columns(actions)],
                               dtype=np.float64)
        blueprint /= blueprint.sum(axis=1, keepdims=True)
        policy = np.load(path / f"policy_P{args.iteration:02d}.npy")
        outside = root_outside(values, chance, blueprint)
        mass = chance.sum(axis=0)
        # P2 sees P1's action and its own hand, but not P1's hand.
        action_values = np.einsum("ha,ahbm,hb->abm", policy, values, chance,
                                  optimize=True)
        best_enter = -action_values.min(axis=2).sum(axis=0) / np.maximum(mass, 1e-30)
        positive = mass > 1e-15
        gaps = best_enter[positive] - outside[positive]
        weights = mass[positive]
        total_h2 += len(gaps)
        violations += int(np.count_nonzero(gaps > 1e-5))
        weighted_gap += float(np.dot(weights, gaps))
        weighted_mass += float(weights.sum())
        worst_gap = max(worst_gap, float(gaps.max()))
        root_max.append((float(gaps.max()), c, r))
    print(json.dumps({
        "iteration": args.iteration,
        "menu": menu,
        "root_p2_hands": total_h2,
        "positive_gaps_over_1e_5": violations,
        "max_p2_enter_gain_over_outside": worst_gap,
        "weighted_mean_signed_gap": weighted_gap / weighted_mass,
        "largest_root_gaps": sorted(root_max, reverse=True)[:5],
    }, indent=2))


if __name__ == "__main__":
    main()
