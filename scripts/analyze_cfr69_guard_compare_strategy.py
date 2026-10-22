"""Measure reached first-response changes for guarded and unguarded LP variants."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.serialization import load_policy
from scripts import run_cfr69_guarded_first_response as runner
from scripts.test_cfr69_guard_objective import save_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--solve", type=Path, required=True)
    args = parser.parse_args()
    base, spec = load_policy(str(runner.B_PATH))
    j, j_spec = load_policy(str(runner.J_PATH))
    assert spec == j_spec
    opponents = {"B": BatchedLimitedBestResponse(base, depth=1),
                 "J": BatchedLimitedBestResponse(j, depth=1)}
    panel = [(int(x["c"]), int(x["r"])) for x in
             json.loads(runner.PANEL_PATH.read_text(encoding="utf-8"))
             ["panels"]["100"]["roots"]]
    opening = np.load(runner.P22_PATH)
    hands = opponents["B"].hands
    deal = np.asarray([[adjustment_factor(spec, (), h0) * adjustment_factor(spec, h0, h1)
                        for h1 in hands] for h0 in hands], dtype=np.float64)
    deal /= deal.sum()
    report = {}
    for opponent_name, opponent in opponents.items():
        first = {c: opponent._probs(1 << c).astype(np.float64)
                 for c in {c for c, _ in panel}}
        masses = {}
        calls = {x: 0.0 for x in ("old_LP", "guarded", "unguarded")}
        tvs = {x: 0.0 for x in ("guarded", "unguarded")}
        top = []
        for c, r in panel:
            subpath = Path("roots") / f"c{c:02d}_r{r:02d}"
            old = np.load(args.candidate / subpath / "policy_guard_objective.npy")
            guarded = np.load(args.solve / subpath / "policy_guarded.npy")
            unguarded = np.load(args.solve / subpath / "policy_unguarded.npy")
            policies = {"old_LP": old, "guarded": guarded, "unguarded": unguarded}
            hand_mass = (deal * opening[:, c, None] * first[c][None, :, r + 1]).sum(axis=1)
            root_mass = float(hand_mass.sum())
            masses[(c, r)] = root_mass
            changes = {}
            for label, policy in policies.items():
                calls[label] += float(np.dot(hand_mass, policy[:, 0]))
                if label != "old_LP":
                    change = float(np.dot(hand_mass, .5 * np.abs(policy - old).sum(axis=1)))
                    tvs[label] += change
                    changes[label] = change / root_mass
            top.append({"root": [c, r], "game_mass": root_mass, **changes})
        panel_mass = sum(masses.values())
        report[opponent_name] = {
            "panel_game_mass": panel_mass,
            "call_per_all_games": calls,
            "call_given_panel": {k: v / panel_mass for k, v in calls.items()},
            "tv_from_old_LP_given_panel": {k: v / panel_mass for k, v in tvs.items()},
            "top_roots_by_unguarded_change": sorted(
                top, key=lambda x: x["game_mass"] * x["unguarded"], reverse=True)[:10],
        }
    save_json(args.solve / "strategy_change.json", report)
    print(json.dumps({k: {a: b for a, b in v.items() if not a.startswith("top_")}
                      for k, v in report.items()}), flush=True)


if __name__ == "__main__":
    main()
