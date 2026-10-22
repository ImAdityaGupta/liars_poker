"""Independent guarded-LP headroom pilot on saved first-response value columns."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.serialization import load_policy
from scripts import run_cfr69_guarded_first_response as runner
from scripts.test_cfr69_guard_objective import entered_values, solve_constrained


def solve_target(values: np.ndarray, chance: np.ndarray, baseline: np.ndarray,
                 targets: np.ndarray, beta: float, time_limit: float,
                 method: str = "highs") -> tuple[np.ndarray, dict]:
    """Maximize entered value plus capped gains, with the same per-hand B guard."""
    actions, h1_count, h2_count, menu_count = values.shape
    p_count = h1_count * actions
    z_count = actions * h2_count
    t_count = h2_count
    nvars = p_count + z_count + t_count
    leaf_count = actions * h2_count * menu_count
    mass = chance.sum(axis=0)
    conditional = chance / np.maximum(mass[None, :], 1e-30)
    rows, cols, data = [], [], []
    for a in range(actions):
        coefficients = -(values[a].astype(np.float64, copy=False) *
                         conditional[:, :, None]).transpose(1, 2, 0)
        coefficients = coefficients.reshape(h2_count * menu_count, h1_count)
        local_rows, hands = np.nonzero(coefficients)
        rows.append((a * h2_count * menu_count + local_rows).astype(np.int32))
        cols.append((hands * actions + a).astype(np.int32))
        data.append(coefficients[local_rows, hands])
    leaf_rows = np.arange(leaf_count, dtype=np.int32)
    action_ids = leaf_rows // (h2_count * menu_count)
    hand2_ids = (leaf_rows // menu_count) % h2_count
    rows.append(leaf_rows)
    cols.append(p_count + action_ids * h2_count + hand2_ids)
    data.append(np.ones(leaf_count, dtype=np.float64))
    for block, signs in ((0, -1.0), (1, -1.0)):
        guard_rows = np.repeat(np.arange(h2_count, dtype=np.int32), actions)
        guard_actions = np.tile(np.arange(actions), h2_count)
        rows.append(leaf_count + block * h2_count + guard_rows)
        cols.append(p_count + guard_actions * h2_count + guard_rows)
        data.append(np.full(len(guard_rows), signs))
    target_rows = leaf_count + h2_count + np.arange(h2_count)
    rows.append(target_rows)
    cols.append(p_count + z_count + np.arange(h2_count))
    data.append(np.ones(h2_count))
    inequalities = coo_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
        shape=(leaf_count + 2 * h2_count, nvars)).tocsr()
    rhs = np.zeros(leaf_count + 2 * h2_count)
    rhs[leaf_count:leaf_count + h2_count] = -baseline + 1e-6
    rhs[leaf_count + h2_count:] = -baseline
    equalities = coo_matrix(
        (np.ones(p_count),
         (np.repeat(np.arange(h1_count), actions), np.arange(p_count))),
        shape=(h1_count, nvars)).tocsr()
    weights = mass / mass.sum()
    objective = np.zeros(nvars)
    objective[p_count:p_count + z_count] = -(1.0 - beta) * np.tile(weights, actions)
    objective[p_count + z_count:] = -beta * weights
    started = time.monotonic()
    result = linprog(
        objective, A_ub=inequalities, b_ub=rhs,
        A_eq=equalities, b_eq=np.ones(h1_count),
        bounds=([(0.0, 1.0)] * p_count + [(-1.0, 1.0)] * z_count +
                [(0.0, float(t)) for t in targets]),
        method=method, options={"time_limit": time_limit})
    if not result.success:
        raise RuntimeError(f"Target LP failed: {result.status} {result.message}")
    policy = result.x[:p_count].reshape(h1_count, actions)
    return policy, {"seconds": time.monotonic() - started,
                    "iterations": int(result.nit), "nonzeros": int(inequalities.nnz),
                    "objective": float(-result.fun), "method": method}


def summary(values: np.ndarray, chance: np.ndarray, blueprint: np.ndarray,
            policy: np.ndarray, targets: np.ndarray) -> dict:
    baseline = entered_values(values, chance, blueprint)
    gain = entered_values(values, chance, policy) - baseline
    weights = chance.sum(axis=0)
    weights /= weights.sum()
    active = weights > 1e-15
    capped = np.minimum(np.maximum(gain, 0.0), targets)
    return {
        "weighted_p1_value": float(np.dot(weights, baseline + gain)),
        "weighted_gain_over_B": float(np.dot(weights, gain)),
        "worst_p2_hand_gain": float(np.min(gain[active])),
        "guard_violations_over_1e_5": int(np.count_nonzero(gain[active] < -1e-5)),
        "weighted_capped_gain": float(np.dot(weights, capped)),
        "target_coverage": (float(np.dot(weights, capped) / np.dot(weights, targets))
                            if np.dot(weights, targets) > 0 else None),
        "positive_gain_hands": int(np.count_nonzero(gain[active] > 1e-5)),
        "mean_tv_from_B": float(0.5 * np.abs(policy - blueprint).sum(axis=1).mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--root-index", type=int, required=True)
    ap.add_argument("--oracle-count", type=int, default=126)
    ap.add_argument("--tau", type=float, default=0.02)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--time-limit", type=float, default=900)
    ap.add_argument("--calibrate-alpha", action="store_true")
    ap.add_argument("--reuse-existing", action="store_true")
    ap.add_argument("--headroom-mode", choices=["oracle", "saved_policies"],
                    default="oracle")
    ap.add_argument("--headroom-only", action="store_true")
    args = ap.parse_args()
    if not (0 <= args.alpha <= 1 and 0 <= args.beta <= 1 and args.tau >= 0):
        raise ValueError("alpha and beta must be in [0,1], tau nonnegative")
    args.out.mkdir(parents=True, exist_ok=True)
    panel_doc = json.loads(runner.PANEL_PATH.read_text(encoding="utf-8"))
    panel = [(int(x["c"]), int(x["r"])) for x in panel_doc["panels"]["100"]["roots"]]
    c, r = panel[args.root_index]
    source_root = args.source / "roots" / f"c{c:02d}_r{r:02d}"
    train_menu = json.loads((args.source / "iteration_22" / "summary.json")
                            .read_text(encoding="utf-8"))["menu"]
    holdout = "R22"
    opening = np.load(runner.P22_PATH)
    base, spec = load_policy(str(runner.B_PATH))
    br = BatchedLimitedBestResponse(base, depth=1)
    hands = br.hands
    deal = np.asarray([[adjustment_factor(spec, (), h0) *
                        adjustment_factor(spec, h0, h1) for h1 in hands]
                       for h0 in hands], dtype=np.float64)
    truth = np.stack(br.truth)
    actions = runner.action_list(r, br.k)
    call = np.empty_like(np.load(source_root / "column_B.npy", mmap_mode="r"))
    for ai, action in enumerate(actions):
        call[ai] = (np.where(truth[r], -1.0, 1.0) if ai == 0 else
                    np.where(truth[action], 1.0, -1.0))
    train = np.stack([
        call if name == "Call" else np.load(
            source_root / f"column_{name}{'_first_only' if runner.responder_first_only(name) else ''}.npy",
            mmap_mode="r") for name in train_menu], axis=-1)
    holdout_column = np.load(source_root / "column_R22_first_only.npy", mmap_mode="r")
    full = np.concatenate((train, holdout_column[..., None]), axis=-1)
    chance = deal * opening[:, c, None]
    mass = chance.sum(axis=0)
    active = np.flatnonzero(mass > 1e-15)
    blueprint = np.asarray(
        br._probs((1 << c) | (1 << r))[:, runner.action_columns(actions)],
        dtype=np.float64)
    blueprint /= np.maximum(blueprint.sum(axis=1, keepdims=True), 1e-30)
    baseline = entered_values(train, chance, blueprint)
    key = f"root_{args.root_index:03d}_c{c:02d}_r{r:02d}"
    headroom_path = args.out / f"{key}_headroom.npy"
    ordinary_path = args.out / f"{key}_ordinary.npy"
    if args.headroom_mode == "saved_policies":
        started = time.monotonic()
        headroom = np.zeros(len(mass), dtype=np.float64)
        for iteration in range(1, 23):
            policy = np.load(source_root / f"policy_P{iteration:02d}.npy")
            gain = entered_values(train, chance, policy) - baseline
            headroom = np.maximum(headroom, gain)
        oracle_seconds = time.monotonic() - started
        print(json.dumps({"event": "saved_policy_headroom", "root": [c, r],
                          "seconds": oracle_seconds,
                          "quantiles": np.quantile(headroom[active],
                                                   [0, .25, .5, .75, 1]).tolist()}),
              flush=True)
        if args.reuse_existing:
            ordinary = np.load(ordinary_path).astype(np.float64)
            ordinary_info = {"reused": True}
        else:
            ordinary, ordinary_info = solve_constrained(
                train, chance, -baseline, 1e-6, args.time_limit)
            np.save(ordinary_path, ordinary.astype(np.float32))
    elif args.reuse_existing:
        headroom = np.load(headroom_path).astype(np.float64)
        ordinary = np.load(ordinary_path).astype(np.float64)
        oracle_seconds = 0.0
        ordinary_info = {"reused": True}
    else:
        headroom = np.zeros(len(mass), dtype=np.float64)
        count = min(args.oracle_count, len(active))
        started = time.monotonic()
        for index, y in enumerate(active[:count], 1):
            supported = chance[:, y] > 0
            local, _ = solve_constrained(
                train[:, supported, y:y+1, :], chance[supported, y:y+1],
                np.zeros(1), 0.0, args.time_limit, enforce_guard=False)
            local_value = entered_values(train[:, supported, y:y+1, :],
                                         chance[supported, y:y+1], local)[0]
            headroom[y] = max(0.0, local_value - baseline[y])
            if index % 10 == 0 or index == count:
                print(json.dumps({"event": "headroom_progress", "root": [c, r],
                                  "completed_hands": index, "total_hands": len(active),
                                  "seconds": round(time.monotonic() - started, 2)}), flush=True)
        oracle_seconds = time.monotonic() - started
        if count < len(active):
            (args.out / f"benchmark_root_{args.root_index:03d}.json").write_text(
                json.dumps({"root": [c, r], "completed_hands": count,
                            "seconds": oracle_seconds}, indent=2), encoding="utf-8")
            return
        ordinary, ordinary_info = solve_constrained(
            train, chance, -baseline, 1e-6, args.time_limit)
        np.save(headroom_path, headroom.astype(np.float32))
        np.save(ordinary_path, ordinary.astype(np.float32))
    available = np.maximum(headroom - args.tau, 0.0)
    alpha = args.alpha
    if args.calibrate_alpha:
        ordinary_gain = np.maximum(entered_values(train, chance, ordinary) - baseline, 0.0)
        eligible = (available > 1e-8) & (mass > 1e-15)
        ratios = ordinary_gain[eligible] / available[eligible]
        sorted_indices = np.argsort(ratios)
        sorted_weights = mass[eligible][sorted_indices]
        midpoint = 0.5 * sorted_weights.sum()
        alpha = min(1.0, float(ratios[sorted_indices[np.searchsorted(
            np.cumsum(sorted_weights), midpoint)]])) if len(ratios) else 0.0
    targets = alpha * available
    if args.headroom_only:
        result = {"root": [c, r], "headroom_mode": args.headroom_mode,
                  "alpha": alpha, "tau": args.tau,
                  "targeted_p2_hands": int(np.count_nonzero(targets > 0)),
                  "headroom_quantiles": np.quantile(headroom[active],
                                                    [0, .25, .5, .75, 1]).tolist(),
                  "ordinary_training": summary(train, chance, blueprint,
                                               ordinary, targets)}
        print(json.dumps({"event": "headroom_only", "result": result}), flush=True)
        return
    targeted, targeted_info = solve_target(
        train, chance, baseline, targets, args.beta, args.time_limit)
    suffix = (f"_{args.headroom_mode}" if args.headroom_mode != "oracle" else "")
    suffix += (f"_calibrated_b{round(100 * args.beta):02d}"
               if args.calibrate_alpha else "")
    np.save(args.out / f"{key}{suffix}_target.npy", targeted.astype(np.float32))
    result = {
        "root": [c, r], "root_index": args.root_index,
        "training_menu": train_menu, "holdout_option": holdout,
        "headroom_seconds": oracle_seconds,
        "alpha": alpha, "beta": args.beta, "tau": args.tau,
        "headroom_mode": args.headroom_mode,
        "calibrated_alpha": args.calibrate_alpha,
        "active_p2_hands": len(active),
        "targeted_p2_hands": int(np.count_nonzero(targets > 0)),
        "headroom_quantiles": np.quantile(headroom[active], [0, .25, .5, .75, 1]).tolist(),
        "ordinary_lp": ordinary_info, "target_lp": targeted_info,
        "mean_tv_target_vs_ordinary": float(0.5 * np.abs(targeted - ordinary).sum(axis=1).mean()),
        "ordinary_training": summary(train, chance, blueprint, ordinary, targets),
        "target_training": summary(train, chance, blueprint, targeted, targets),
        "ordinary_with_holdout": summary(full, chance, blueprint, ordinary, targets),
        "target_with_holdout": summary(full, chance, blueprint, targeted, targets),
    }
    (args.out / f"{key}{suffix}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"event": "complete", "result": result}), flush=True)


if __name__ == "__main__":
    main()
