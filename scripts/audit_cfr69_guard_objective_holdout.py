"""Audit a guard-objective candidate against the unused R4 continuation column."""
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
from scripts import run_cfr69_guarded_first_response as runner
from scripts.test_cfr69_guard_objective import entered_values


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--iteration", type=int, default=4)
    parser.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.25, 0.5, 1.0])
    args = parser.parse_args()
    menu = json.loads((args.source / f"iteration_{args.iteration:02d}" /
                       "summary.json").read_text(encoding="utf-8"))["menu"]
    if "R4" in menu:
        raise ValueError("R4 must be held out of the solved menu")
    panel = [(int(item["c"]), int(item["r"])) for item in
             json.loads(runner.PANEL_PATH.read_text(encoding="utf-8"))
             ["panels"]["100"]["roots"]]
    opening = np.load(runner.P22_PATH)
    base, spec = load_policy(str(runner.B_PATH))
    br = BatchedLimitedBestResponse(base, depth=1)
    deal = np.asarray([
        [adjustment_factor(spec, (), h0) * adjustment_factor(spec, h0, h1)
         for h1 in br.hands] for h0 in br.hands], dtype=np.float64)
    truth = np.stack(br.truth)
    rows = []
    for c, r in panel:
        root = args.source / "roots" / f"c{c:02d}_r{r:02d}"
        holdout = root / "column_R4_first_only.npy"
        candidate_file = (args.candidate / "roots" / f"c{c:02d}_r{r:02d}" /
                          "policy_guard_objective.npy")
        if not holdout.exists() or not candidate_file.exists():
            continue
        actions = runner.action_list(r, br.k)
        call = np.empty_like(np.load(root / "column_B.npy", mmap_mode="r"))
        for ai, action in enumerate(actions):
            call[ai] = (np.where(truth[r], -1.0, 1.0) if ai == 0 else
                        np.where(truth[action], 1.0, -1.0))
        values = np.stack([
            call if name == "Call" else np.load(
                root / f"column_{name}{'_first_only' if runner.responder_first_only(name) else ''}.npy",
                mmap_mode="r") for name in [*menu, "R4"]], axis=-1)
        chance = deal * opening[:, c, None]
        mass = chance.sum(axis=0)
        active = mass > 1e-15
        blueprint = np.asarray(br._probs((1 << c) | (1 << r))
                               [:, runner.action_columns(actions)], dtype=np.float64)
        blueprint /= np.maximum(blueprint.sum(axis=1, keepdims=True), 1e-30)
        p04 = np.load(root / f"policy_P{args.iteration:02d}.npy")
        candidate = np.load(candidate_file)
        outside = runner.root_outside(values, chance, blueprint)
        b_val = entered_values(values, chance, blueprint)
        p04_val = entered_values(values, chance, p04)
        r4 = values[..., -1]
        r4_p04 = np.einsum("ha,ahb,hb->", p04, r4, chance) / chance.sum()
        policy_stats = {}
        for alpha in args.alphas:
            mixed = (1 - alpha) * p04 + alpha * candidate
            entered = entered_values(values, chance, mixed)
            gap = -entered[active] - outside[active]
            policy_stats[f"alpha_{alpha:.2f}"] = {
                "mean_p1_value": float(np.dot(entered, mass) / mass.sum()),
                "R4_value": float(np.einsum("ha,ahb,hb->", mixed, r4, chance) /
                                  chance.sum()),
                "guard_violations_gt_1e_5": int(np.count_nonzero(gap > 1e-5)),
                "max_guard_p2_gain": float(gap.max(initial=0.0)),
            }
        rows.append({
            "root": [c, r], "root_counterfactual_mass": float(chance.sum()),
            "mean_p1_value_B": float(np.dot(b_val, mass) / mass.sum()),
            "mean_p1_value_P04": float(np.dot(p04_val, mass) / mass.sum()),
            "R4_value_P04": float(r4_p04),
            "policies": policy_stats,
        })
    total_mass = sum(row["root_counterfactual_mass"] for row in rows)
    alpha_summaries = {}
    for alpha in args.alphas:
        key = f"alpha_{alpha:.2f}"
        alpha_summaries[key] = {
            "weighted_entered_gain_P1_vs_P04": sum(
                row["root_counterfactual_mass"] *
                (row["policies"][key]["mean_p1_value"] - row["mean_p1_value_P04"])
                for row in rows) / total_mass if rows else None,
            "weighted_R4_gain_P1_vs_P04": sum(
                row["root_counterfactual_mass"] *
                (row["policies"][key]["R4_value"] - row["R4_value_P04"])
                for row in rows) / total_mass if rows else None,
            "guard_violations_gt_1e_5": sum(
                row["policies"][key]["guard_violations_gt_1e_5"] for row in rows),
            "max_guard_p2_gain": max((row["policies"][key]["max_guard_p2_gain"]
                                      for row in rows), default=None),
        }
    summary = {
        "roots_with_R4_and_candidate": len(rows),
        "menu": [*menu, "R4"],
        "alphas": alpha_summaries,
        "roots": rows,
    }
    out = args.candidate / "holdout_R4_audit.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "roots"}),
          flush=True)


if __name__ == "__main__":
    main()
