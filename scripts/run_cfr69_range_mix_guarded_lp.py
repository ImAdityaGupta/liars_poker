"""Re-solve the 200 guarded first-response roots with a 50/50 B/J range objective.

The saved payoff columns and the full-support B-reference guard are reused.
Only the LP objective weights over P2 hands change.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.serialization import load_policy
from scripts import run_cfr69_guarded_first_response as runner
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout
from scripts.evaluate_cfr69_guard_compare import fixed_score
from scripts.evaluate_cfr69_guard_objective import paired_gain, save_json
from scripts.test_cfr69_guard_objective import entered_values, solve_constrained


def root_columns(root_dir: Path, menu: list[str], truth: np.ndarray,
                 actions: list[int], current_claim: int) -> np.ndarray:
    template = np.load(root_dir / "column_B.npy", mmap_mode="r")
    call = np.empty_like(template)
    for ai, action in enumerate(actions):
        if ai == 0:
            call[ai] = np.where(truth[current_claim], -1.0, 1.0)
        else:
            call[ai] = np.where(truth[action], 1.0, -1.0)
    return np.stack([
        call if name == "Call" else np.load(
            root_dir / f"column_{name}{'_first_only' if runner.responder_first_only(name) else ''}.npy",
            mmap_mode="r") for name in menu], axis=-1)


def load_rows(root_list, roots_a: Path, roots_b: Path, opening: np.ndarray,
              k: int) -> dict[int, np.ndarray]:
    rows = {}
    for index, (c, r) in enumerate(root_list):
        base_dir = roots_a if index < 100 else roots_b
        directory = base_dir / "roots" / f"c{c:02d}_r{r:02d}"
        file = "policy_guard_objective.npy"
        policy = np.load(directory / file)
        hid, row = runner.make_response_rows((c, r), runner.action_list(r, k), policy)
        if hid in rows:
            raise AssertionError(f"Duplicate public root {(c, r)}")
        rows[hid] = row
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--first-source", type=Path, required=True,
                        help="Source containing seven-option columns for roots 0-99")
    parser.add_argument("--second-source", type=Path, required=True,
                        help="Source containing four-option columns for roots 100-199")
    parser.add_argument("--first-policy", type=Path, required=True,
                        help="Saved guarded policy tables for roots 0-99")
    parser.add_argument("--second-policy", type=Path, required=True,
                        help="Saved guarded policy tables for roots 100-199")
    parser.add_argument("--mix-b", type=float, default=0.5)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int, default=200)
    parser.add_argument("--skip-evaluation", action="store_true")
    parser.add_argument("--worker-mode", action="store_true",
                        help="Solve a disjoint root slice; leave run-level status to the coordinator")
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--solver-method", choices=("highs", "highs-ds", "highs-ipm"),
                        default="highs")
    args = parser.parse_args()
    if not 0 <= args.mix_b <= 1:
        raise ValueError("--mix-b must be between zero and one")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    runner.RUN = out
    torch.set_num_threads(1)
    torch.cuda.set_device(0)

    panel_doc = json.loads(runner.PANEL_PATH.read_text(encoding="utf-8"))
    panel = [(int(x["c"]), int(x["r"])) for x in panel_doc["panels"]["200"]["roots"]]
    if len(panel) != 200:
        raise AssertionError(f"Expected 200 roots, got {len(panel)}")
    if not 0 <= args.start_index < args.end_index <= 200:
        raise ValueError("Select a nonempty range within the 200-root panel")
    opening = np.load(runner.P22_PATH).astype(np.float32)
    base, spec = load_policy(str(runner.B_PATH))
    base.device = torch.device("cuda")
    base.model_p1.to(base.device)
    base.model_p2.to(base.device)
    base.eval()
    j_policy, j_spec = load_policy(str(runner.J_PATH))
    if j_spec != spec:
        raise AssertionError("B and J game specs differ")
    j_policy.device = torch.device("cuda")
    j_policy.model_p1.to(j_policy.device)
    j_policy.model_p2.to(j_policy.device)
    j_policy.eval()
    br_b = BatchedLimitedBestResponse(base, depth=1)
    br_j = BatchedLimitedBestResponse(j_policy, depth=1)
    deal = np.asarray([[adjustment_factor(spec, (), h0) *
                        adjustment_factor(spec, h0, h1)
                        for h1 in br_b.hands] for h0 in br_b.hands], dtype=np.float64)
    truth = np.stack(br_b.truth)
    created = datetime.now(timezone.utc).isoformat()
    manifest = {
        "created_utc": created,
        "roots": 200,
        "objective": "50/50 mixture of B- and J-conditioned P2 hand ranges given the observed first raise",
        "guard": "original full-support counterfactual weights and original finite menu at every root",
        "mix_b": args.mix_b,
        "mix_j": 1 - args.mix_b,
        "first_root_menu": ["B", "J", "Call", "R0", "R1", "R2", "R3"],
        "second_root_menu": ["B", "J", "Call", "R3"],
        "first_columns": str(args.first_source),
        "second_columns": str(args.second_source),
        "first_policy": str(args.first_policy),
        "second_policy": str(args.second_policy),
    }
    manifest_path = out / "manifest.json"
    if args.worker_mode:
        pass
    elif manifest_path.exists():
        prior = json.loads(manifest_path.read_text(encoding="utf-8"))
        if prior != manifest:
            # created_utc is expected to differ on resume; compare stable fields.
            for key, value in manifest.items():
                if key != "created_utc" and prior.get(key) != value:
                    raise ValueError(f"Resume manifest mismatch for {key}")
    else:
        save_json(manifest_path, manifest)

    selected_panel = panel[args.start_index:args.end_index]
    if not args.worker_mode:
        save_json(out / "status.json", {"stage": "solving", "completed": args.start_index,
                                        "total": len(panel), "updated_utc": created})
    policy_rows = {}
    summaries = []
    for offset, (c, r) in enumerate(selected_panel):
        index = args.start_index + offset
        directory = args.first_source if index < 100 else args.second_source
        root_dir = directory / "roots" / f"c{c:02d}_r{r:02d}"
        old_policy_dir = args.first_policy if index < 100 else args.second_policy
        old_policy_path = old_policy_dir / "roots" / f"c{c:02d}_r{r:02d}" / "policy_guard_objective.npy"
        out_root = out / "roots" / f"c{c:02d}_r{r:02d}"
        out_policy_path = out_root / "policy_range_mix.npy"
        if (out_root / "summary.json").exists() and out_policy_path.exists():
            policy = np.load(out_policy_path)
            item = json.loads((out_root / "summary.json").read_text(encoding="utf-8"))
        else:
            started = time.monotonic()
            actions = runner.action_list(r, br_b.k)
            menu = (manifest["first_root_menu"] if index < 100
                    else manifest["second_root_menu"])
            values = root_columns(root_dir, menu, truth, actions, r)
            chance = deal * opening[:, c, None]
            blueprint = np.asarray(br_b._probs((1 << c) | (1 << r))[
                :, runner.action_columns(actions)], dtype=np.float64)
            blueprint /= np.maximum(blueprint.sum(axis=1, keepdims=True), 1e-30)
            outside = runner.root_outside(values, chance, blueprint)

            # Build q_B(h2 | c,r) and q_J(h2 | c,r). Keep the unconditioned
            # chance tensor above for every guard constraint.
            prior_h2 = chance.sum(axis=0)
            history = 1 << c
            p_b = br_b._probs(history)[:, r + 1].astype(np.float64)
            p_j = br_j._probs(history)[:, r + 1].astype(np.float64)
            b_mass = prior_h2 * p_b
            j_mass = prior_h2 * p_j
            if b_mass.sum() <= 0 or j_mass.sum() <= 0:
                raise AssertionError(f"Model gives zero probability to root {(c, r)}")
            q_b = b_mass / b_mass.sum()
            q_j = j_mass / j_mass.sum()
            q_mix = args.mix_b * q_b + (1 - args.mix_b) * q_j

            policy, lp = solve_constrained(
                values, chance, outside, 1e-6, 900, method=args.solver_method,
                objective_hand_weights=q_mix)
            old_policy = np.load(old_policy_path)
            active = prior_h2 > 1e-15
            entry_new = entered_values(values, chance, policy)
            entry_old = entered_values(values, chance, old_policy)
            entry_b = entered_values(values, chance, blueprint)
            gap = -entry_new[active] - outside[active]
            if gap.max(initial=0.0) > 1.1e-5:
                raise AssertionError(f"Guard violation at {(c,r)}: {gap.max()}")
            if not np.allclose(policy.sum(axis=1), 1.0, atol=1e-5):
                raise AssertionError(f"Unnormalized policy at {(c,r)}")
            out_root.mkdir(parents=True, exist_ok=True)
            np.save(out_policy_path, policy.astype(np.float32))
            item = {
                "root_index": index,
                "root": [c, r],
                "menu": menu,
                "b_range_probability": float(np.dot(q_mix, p_b)),
                "j_range_probability": float(np.dot(q_mix, p_j)),
                "tv_b_vs_j_range": float(0.5 * np.abs(q_b - q_j).sum()),
                "objective_p1_old": float(np.dot(args.mix_b * q_b + (1-args.mix_b) * q_j,
                                                  entry_old)),
                "objective_p1_new": float(np.dot(q_mix, entry_new)),
                "counterfactual_p1_B": float(np.dot(prior_h2 / prior_h2.sum(), entry_b)),
                "counterfactual_p1_new": float(np.dot(prior_h2 / prior_h2.sum(), entry_new)),
                "max_guard_excess_p2": float(gap.max(initial=0.0)),
                "guard_violations_gt_1e_5": int(np.count_nonzero(gap > 1e-5)),
                "mean_tv_from_saved_policy": float(0.5 * np.abs(policy-old_policy).sum(axis=1).mean()),
                "elapsed_seconds": time.monotonic() - started,
                **lp,
            }
            save_json(out_root / "summary.json", item)
        hid, row = runner.make_response_rows((c, r), runner.action_list(r, br_b.k), policy)
        policy_rows[hid] = row
        summaries.append(item)
        status = {"stage": "solving", "completed": index + 1, "total": len(panel),
                  "current_root": [c, r], "updated_utc": datetime.now(timezone.utc).isoformat(),
                  "latest": item}
        if args.worker_mode:
            save_json(out / "worker_status" / f"worker_{args.worker_id:02d}.json", status)
        else:
            save_json(out / "status.json", status)
            with (out / "progress.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"event": "root_solved", **item}) + "\n")
            print(json.dumps(status), flush=True)
        if not args.worker_mode and (index + 1) % 10 == 0:
            save_json(out / "summary.json", {"completed_roots": index + 1,
                                             "total_roots": 200,
                                             "mean_tv_from_saved_policy": float(np.mean([
                                                 x["mean_tv_from_saved_policy"] for x in summaries]))})

    if args.start_index != 0 or args.end_index != 200:
        if not args.worker_mode:
            save_json(out / "status.json", {"stage": "selected_roots_complete",
                                            "completed": args.end_index, "total": 200,
                                            "updated_utc": datetime.now(timezone.utc).isoformat()})
        return

    # Rebuild all rows so this phase can also resume after a solve-only launch.
    policy_rows = load_rows(panel, args.first_policy, args.second_policy, opening, br_b.k)
    for index, (c, r) in enumerate(panel):
        pol = np.load(out / "roots" / f"c{c:02d}_r{r:02d}" / "policy_range_mix.npy")
        hid, row = runner.make_response_rows((c, r), runner.action_list(r, br_b.k), pol)
        policy_rows[hid] = row
    save_json(out / "summary.json", {"completed_roots": 200, "total_roots": 200,
                                     "mean_tv_from_saved_policy": float(np.mean([
                                         x["mean_tv_from_saved_policy"] for x in summaries]))})
    if args.skip_evaluation:
        save_json(out / "status.json", {"stage": "solved", "completed": 200,
                                        "total": 200, "updated_utc": datetime.now(timezone.utc).isoformat()})
        return

    save_json(out / "status.json", {"stage": "evaluating", "completed": 200,
                                    "total": 200, "updated_utc": datetime.now(timezone.utc).isoformat()})
    baseline_root = Path("artifacts/cfr69_panel200_first_only_20261021")
    baseline_rows = load_rows(panel, args.first_policy, args.second_policy, opening, br_b.k)
    for opponent in ("B", "J"):
        engine = BatchedOpeningRollout(str(runner.B_PATH), "cuda",
                                       opponent=str(runner.J_PATH) if opponent == "J" else None)
        base_score_path = baseline_root / "evaluation" / f"score_{opponent}_LP_200_first_only.json"
        base_score = json.loads(base_score_path.read_text(encoding="utf-8"))
        candidate_score = fixed_score(engine, spec, opening, policy_rows, 16, 8192)
        save_json(out / "evaluation" / f"score_{opponent}_range_mix.json", candidate_score)
        gain = paired_gain(base_score, candidate_score)
        save_json(out / "evaluation" / f"summary_{opponent}.json", {
            "baseline_p1_win": 1-base_score["p2_win_probability"],
            "range_mix_p1_win": 1-candidate_score["p2_win_probability"],
            "paired_p1_gain": gain,
        })
        del engine
        gc.collect()
        torch.cuda.empty_cache()
        save_json(out / "status.json", {"stage": "evaluating", "completed": 200,
                                        "total": 200, "opponent": opponent,
                                        "updated_utc": datetime.now(timezone.utc).isoformat()})

    # Reuse the saved baseline responder score; build only the new policy's D1.
    base_score_path = baseline_root / "evaluation" / "score_D1_LP_200_first_only.json"
    base_score = json.loads(base_score_path.read_text(encoding="utf-8"))
    runner.EVAL_REPS = 64
    runner.EVAL_GAMES = 16384
    d1_score, responder = runner.fresh_responder_score(None, spec, opening, policy_rows, base)
    save_json(out / "evaluation" / "score_D1_range_mix.json", d1_score)
    save_json(out / "evaluation" / "summary_D1.json", {
        "baseline_p1_win": 1-base_score["p2_win_probability"],
        "range_mix_p1_win": 1-d1_score["p2_win_probability"],
        "paired_p1_gain": paired_gain(base_score, d1_score),
    })
    del responder
    save_json(out / "status.json", {"stage": "complete", "completed": 200,
                                    "total": 200, "updated_utc": datetime.now(timezone.utc).isoformat()})


if __name__ == "__main__":
    main()
