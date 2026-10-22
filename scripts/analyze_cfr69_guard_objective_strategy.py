"""Measure reached first-response changes from P04 to its constrained LP policy."""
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
from scripts import run_cfr69_guarded_first_response as runner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--iteration", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    base, spec = load_policy(str(runner.B_PATH))
    j, j_spec = load_policy(str(runner.J_PATH))
    if j_spec != spec:
        raise ValueError("B/J game specifications differ")
    base_br = BatchedLimitedBestResponse(base, depth=1)
    j_br = BatchedLimitedBestResponse(j, depth=1)
    panel = [(int(item["c"]), int(item["r"])) for item in
             json.loads(runner.PANEL_PATH.read_text(encoding="utf-8"))
             ["panels"]["100"]["roots"]]
    opening = np.load(runner.P22_PATH)
    deal = np.asarray([
        [adjustment_factor(spec, (), h0) * adjustment_factor(spec, h0, h1)
         for h1 in base_br.hands] for h0 in base_br.hands], dtype=np.float64)
    deal /= deal.sum()
    report = {}
    for name, opponent in (("B", base_br), ("J", j_br)):
        first_rows = {c: opponent._probs(1 << c).astype(np.float64)
                      for c in {c for c, _ in panel}}
        root_data = []
        panel_mass = 0.0
        tv_mass = 0.0
        p04_call = 0.0
        candidate_call = 0.0
        p04_claim = 0.0
        candidate_claim = 0.0
        p04_raise_mass = 0.0
        candidate_raise_mass = 0.0
        for c, r in panel:
            root = args.source / "roots" / f"c{c:02d}_r{r:02d}"
            cand = args.candidate / "roots" / f"c{c:02d}_r{r:02d}"
            p04 = np.load(root / f"policy_P{args.iteration:02d}.npy")
            candidate = np.load(cand / "policy_guard_objective.npy")
            hand_mass = (deal * opening[:, c, None] *
                         first_rows[c][None, :, r + 1]).sum(axis=1)
            root_mass = float(hand_mass.sum())
            actions = runner.action_list(r, base_br.k)
            claim_ids = np.asarray([0 if i == 0 else a for i, a in enumerate(actions)])
            tv = float(np.dot(hand_mass,
                              0.5 * np.abs(candidate - p04).sum(axis=1)))
            panel_mass += root_mass
            tv_mass += tv
            p04_call += float(np.dot(hand_mass, p04[:, 0]))
            candidate_call += float(np.dot(hand_mass, candidate[:, 0]))
            p04_raise_mass += float(np.dot(hand_mass, 1 - p04[:, 0]))
            candidate_raise_mass += float(np.dot(hand_mass, 1 - candidate[:, 0]))
            p04_claim += float(np.dot(hand_mass,
                                      (p04 * claim_ids[None, :]).sum(axis=1)))
            candidate_claim += float(np.dot(hand_mass,
                                            (candidate * claim_ids[None, :]).sum(axis=1)))
            root_data.append({"root": [c, r], "game_mass": root_mass,
                              "weighted_tv": tv, "conditional_tv": tv / root_mass,
                              "P04_call": float(np.dot(hand_mass, p04[:, 0]) / root_mass),
                              "candidate_call": float(np.dot(hand_mass,
                                                            candidate[:, 0]) / root_mass)})
        report[name] = {
            "panel_game_mass": panel_mass,
            "tv_per_all_games": tv_mass,
            "mean_tv_given_panel": tv_mass / panel_mass,
            "P04_call_per_all_games": p04_call,
            "candidate_call_per_all_games": candidate_call,
            "P04_call_given_panel": p04_call / panel_mass,
            "candidate_call_given_panel": candidate_call / panel_mass,
            "P04_mean_claim_id_given_raise": p04_claim / p04_raise_mass,
            "candidate_mean_claim_id_given_raise": candidate_claim / candidate_raise_mass,
            "top_roots_by_weighted_change": sorted(
                root_data, key=lambda row: row["weighted_tv"], reverse=True)[:10],
        }
    target = args.candidate / "strategy_change_vs_P04.json"
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({name: {k: v for k, v in data.items()
                             if k != "top_roots_by_weighted_change"}
                      for name, data in report.items()}), flush=True)


if __name__ == "__main__":
    main()
