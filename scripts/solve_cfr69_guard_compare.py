"""Solve guarded and unguarded LPs on the same enlarged first-response menu."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.serialization import load_policy
from scripts import run_cfr69_guarded_first_response as runner
from scripts.test_cfr69_guard_objective import entered_values, save_json, solve_constrained


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--new-option", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int, default=100)
    parser.add_argument("--time-limit", type=float, default=900)
    parser.add_argument("--method", choices=["highs", "highs-ipm", "highs-ds"], default="highs")
    parser.add_argument("--reuse-guarded-policy", action="store_true")
    parser.add_argument("--wait-for-columns", action="store_true")
    parser.add_argument("--wait-timeout", type=float, default=7200)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    menu = json.loads((args.source / "iteration_04" / "summary.json")
                      .read_text(encoding="utf-8"))["menu"]
    assert menu == ["B", "J", "Call", "R0", "R1", "R2", "R3"], menu
    panel = [(int(x["c"]), int(x["r"])) for x in
             json.loads(runner.PANEL_PATH.read_text(encoding="utf-8"))
             ["panels"]["100"]["roots"]]
    opening = np.load(runner.P22_PATH)
    base, spec = load_policy(str(runner.B_PATH))
    br = BatchedLimitedBestResponse(base, depth=1)
    deal = np.asarray([[adjustment_factor(spec, (), h0) * adjustment_factor(spec, h0, h1)
                        for h1 in br.hands] for h0 in br.hands], dtype=np.float64)
    truth = np.stack(br.truth)
    save_json(args.out / f"manifest_{args.start_index:03d}_{args.end_index:03d}.json", {
        "source": str(args.source), "new_option": str(args.new_option),
        "candidate": str(args.candidate), "menu": [*menu, "R5_LP_candidate_first_only"],
        "root_count": len(panel), "guard_reference": "B response with enlarged menu",
        "guard_tolerance": 1e-6, "unguarded": "no per-P2-hand root constraint",
    })
    for index in range(args.start_index, min(args.end_index, len(panel))):
        c, r = panel[index]
        source_root = args.source / "roots" / f"c{c:02d}_r{r:02d}"
        out_root = args.out / "roots" / f"c{c:02d}_r{r:02d}"
        out_root.mkdir(parents=True, exist_ok=True)
        result_path = out_root / "comparison.json"
        if result_path.exists():
            print(json.dumps({"index": index, "root": [c, r], "already_complete": True}), flush=True)
            continue
        actions = runner.action_list(r, br.k)
        call = np.empty_like(np.load(source_root / "column_B.npy", mmap_mode="r"))
        for ai, action in enumerate(actions):
            call[ai] = (np.where(truth[r], -1.0, 1.0) if ai == 0 else
                        np.where(truth[action], 1.0, -1.0))
        columns = [call if name == "Call" else np.load(
            source_root / f"column_{name}{'_first_only' if runner.responder_first_only(name) else ''}.npy",
            mmap_mode="r") for name in menu]
        new_column = (args.new_option / "roots" / f"c{c:02d}_r{r:02d}" /
                      "column_R5_first_only.npy")
        if args.wait_for_columns:
            waited = time.monotonic()
            while not new_column.exists():
                if time.monotonic() - waited > args.wait_timeout:
                    raise TimeoutError(f"R5 column did not arrive: {new_column}")
                time.sleep(5)
        columns.append(np.load(new_column, mmap_mode="r"))
        values = np.stack(columns, axis=-1)
        chance = deal * opening[:, c, None]
        mass = chance.sum(axis=0)
        active = mass > 1e-15
        blueprint = np.asarray(br._probs((1 << c) | (1 << r))[:, runner.action_columns(actions)],
                               dtype=np.float64)
        blueprint /= np.maximum(blueprint.sum(axis=1, keepdims=True), 1e-30)
        outside = runner.root_outside(values, chance, blueprint)
        previous = np.load(args.candidate / "roots" / f"c{c:02d}_r{r:02d}" /
                           "policy_guard_objective.npy")
        policies = {}
        summaries = {}
        started = time.monotonic()
        for label, guarded in (("guarded", True), ("unguarded", False)):
            policy_path = out_root / f"policy_{label}.npy"
            if guarded and args.reuse_guarded_policy and policy_path.exists():
                policy = np.load(policy_path)
                details = {"reused_saved_guarded_policy": True, "lp_seconds": 0.0,
                           "enforce_guard": True, "method": "saved_prior_solve"}
            else:
                policy, details = solve_constrained(
                    values, chance, outside, 1e-6, args.time_limit,
                    enforce_guard=guarded, method=args.method)
            entered = entered_values(values, chance, policy)
            gap = -entered[active] - outside[active]
            if guarded and gap.max(initial=-np.inf) > 1.1e-5:
                raise AssertionError(f"Guarded result violated in-sample bound: {gap.max()}")
            if not np.allclose(policy.sum(axis=1), 1.0, atol=1e-5):
                raise AssertionError("Policy row normalization failed")
            policies[label] = policy
            summaries[label] = {
                **details,
                "entered_p1_value": float(np.dot(entered, mass) / mass.sum()),
                "max_p2_excess_over_B": float(gap.max(initial=0.0)),
                "guard_violations_gt_1e_5": int(np.count_nonzero(gap > 1e-5)),
                "mean_tv_from_old_LP": float(.5 * np.abs(policy - previous).sum(axis=1).mean()),
            }
            np.save(policy_path, policy.astype(np.float32))
        old_entered = entered_values(values, chance, previous)
        summary = {"index": index, "root": [c, r], "actions": len(actions),
                   "old_LP_entered_p1_value": float(np.dot(old_entered, mass) / mass.sum()),
                   "mean_tv_between_new_policies": float(
                       .5 * np.abs(policies["guarded"] - policies["unguarded"]).sum(axis=1).mean()),
                   "elapsed_seconds": time.monotonic() - started,
                   "policies": summaries}
        save_json(result_path, summary)
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
