"""Aggregate the enlarged-menu LP solves and audit an unused R4 option."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.serialization import load_policy
from scripts import run_cfr69_guarded_first_response as runner
from scripts.test_cfr69_guard_objective import entered_values, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--new-option", type=Path, required=True)
    parser.add_argument("--solve", type=Path, required=True)
    args = parser.parse_args()
    menu = json.loads((args.source / "iteration_04" / "summary.json")
                      .read_text(encoding="utf-8"))["menu"]
    panel = [(int(x["c"]), int(x["r"])) for x in
             json.loads(runner.PANEL_PATH.read_text(encoding="utf-8"))
             ["panels"]["100"]["roots"]]
    summaries = []
    for c, r in panel:
        path = args.solve / "roots" / f"c{c:02d}_r{r:02d}" / "comparison.json"
        summaries.append(json.loads(path.read_text(encoding="utf-8")))
    in_sample = {
        "root_count": len(summaries),
        "mean_tv_between_policies": float(np.mean([x["mean_tv_between_new_policies"] for x in summaries])),
        "guarded_mean_tv_from_old_LP": float(np.mean([x["policies"]["guarded"]["mean_tv_from_old_LP"] for x in summaries])),
        "unguarded_mean_tv_from_old_LP": float(np.mean([x["policies"]["unguarded"]["mean_tv_from_old_LP"] for x in summaries])),
        "guarded_violations_gt_1e_5": sum(x["policies"]["guarded"]["guard_violations_gt_1e_5"] for x in summaries),
        "unguarded_violations_gt_1e_5": sum(x["policies"]["unguarded"]["guard_violations_gt_1e_5"] for x in summaries),
        "unguarded_max_p2_excess_over_B": max(x["policies"]["unguarded"]["max_p2_excess_over_B"] for x in summaries),
        "mean_entered_p1_gain_guarded_vs_old_LP_unweighted": float(np.mean([
            x["policies"]["guarded"]["entered_p1_value"] - x["old_LP_entered_p1_value"] for x in summaries])),
        "mean_entered_p1_gain_unguarded_vs_old_LP_unweighted": float(np.mean([
            x["policies"]["unguarded"]["entered_p1_value"] - x["old_LP_entered_p1_value"] for x in summaries])),
        "sum_lp_seconds_guarded": sum(x["policies"]["guarded"]["lp_seconds"] for x in summaries),
        "sum_lp_seconds_unguarded": sum(x["policies"]["unguarded"]["lp_seconds"] for x in summaries),
    }
    opening = np.load(runner.P22_PATH)
    base, spec = load_policy(str(runner.B_PATH))
    br = BatchedLimitedBestResponse(base, depth=1)
    deal = np.asarray([[adjustment_factor(spec, (), h0) * adjustment_factor(spec, h0, h1)
                        for h1 in br.hands] for h0 in br.hands], dtype=np.float64)
    truth = np.stack(br.truth)
    holdout_rows = []
    for c, r in panel:
        source_root = args.source / "roots" / f"c{c:02d}_r{r:02d}"
        r4_path = source_root / "column_R4_first_only.npy"
        if not r4_path.exists():
            continue
        actions = runner.action_list(r, br.k)
        call = np.empty_like(np.load(source_root / "column_B.npy", mmap_mode="r"))
        for ai, action in enumerate(actions):
            call[ai] = (np.where(truth[r], -1.0, 1.0) if ai == 0 else
                        np.where(truth[action], 1.0, -1.0))
        columns = [call if name == "Call" else np.load(
            source_root / f"column_{name}{'_first_only' if runner.responder_first_only(name) else ''}.npy",
            mmap_mode="r") for name in menu]
        columns.append(np.load(args.new_option / "roots" / f"c{c:02d}_r{r:02d}" /
                               "column_R5_first_only.npy", mmap_mode="r"))
        columns.append(np.load(r4_path, mmap_mode="r"))
        values = np.stack(columns, axis=-1)
        chance = deal * opening[:, c, None]
        mass = chance.sum(axis=0)
        active = mass > 1e-15
        blueprint = np.asarray(br._probs((1 << c) | (1 << r))[:, runner.action_columns(actions)],
                               dtype=np.float64)
        blueprint /= np.maximum(blueprint.sum(axis=1, keepdims=True), 1e-30)
        outside = runner.root_outside(values, chance, blueprint)
        candidates = {
            "P04": np.load(source_root / "policy_P04.npy"),
            "LP_old": np.load(args.candidate / "roots" / f"c{c:02d}_r{r:02d}" /
                              "policy_guard_objective.npy"),
            "LP_guarded_new": np.load(args.solve / "roots" / f"c{c:02d}_r{r:02d}" /
                                      "policy_guarded.npy"),
            "LP_unguarded_new": np.load(args.solve / "roots" / f"c{c:02d}_r{r:02d}" /
                                        "policy_unguarded.npy"),
        }
        row = {"root": [c, r], "counterfactual_mass": float(chance.sum()), "policies": {}}
        for label, policy in candidates.items():
            entered = entered_values(values, chance, policy)
            gap = -entered[active] - outside[active]
            r4 = values[..., -1]
            row["policies"][label] = {
                "entered_p1_value": float(np.dot(entered, mass) / mass.sum()),
                "R4_p1_value": float(np.einsum("ha,ahb,hb->", policy, r4, chance) / chance.sum()),
                "violations_gt_1e_5": int(np.count_nonzero(gap > 1e-5)),
                "max_p2_excess": float(gap.max(initial=0.0)),
            }
        holdout_rows.append(row)
    total_mass = sum(x["counterfactual_mass"] for x in holdout_rows)
    holdout = {"root_count": len(holdout_rows), "menu": [*menu, "R5", "R4_heldout"],
               "policies": {}, "roots": holdout_rows}
    for label in ("P04", "LP_old", "LP_guarded_new", "LP_unguarded_new"):
        holdout["policies"][label] = {
            "weighted_entered_p1_value": sum(x["counterfactual_mass"] *
                x["policies"][label]["entered_p1_value"] for x in holdout_rows) / total_mass,
            "weighted_R4_p1_value": sum(x["counterfactual_mass"] *
                x["policies"][label]["R4_p1_value"] for x in holdout_rows) / total_mass,
            "guard_violations_gt_1e_5": sum(x["policies"][label]["violations_gt_1e_5"] for x in holdout_rows),
            "max_p2_excess": max(x["policies"][label]["max_p2_excess"] for x in holdout_rows),
        }
    save_json(args.solve / "aggregate_summary.json", in_sample)
    save_json(args.solve / "holdout_R4_audit.json", holdout)
    print(json.dumps({"in_sample": in_sample,
                      "holdout": {k: v for k, v in holdout.items() if k != "roots"}}), flush=True)


if __name__ == "__main__":
    main()
