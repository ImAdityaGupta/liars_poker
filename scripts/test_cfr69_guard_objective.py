"""Maximize entered-game value subject to the saved B-reference root guard.

The source run is read only. The LP uses exactly its stored continuation menu
and payoff columns; a separate evaluation should test the resulting policy.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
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


def save_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    temporary.replace(path)


def entered_values(values: np.ndarray, chance: np.ndarray,
                   policy: np.ndarray) -> np.ndarray:
    """Worst menu payoff for P1, conditional on each P2 hand."""
    by_action = np.einsum("ha,ahbm,hb->abm", policy, values, chance,
                          optimize=True)
    mass = chance.sum(axis=0)
    return by_action.min(axis=2).sum(axis=0) / np.maximum(mass, 1e-30)


def solve_constrained(values: np.ndarray, chance: np.ndarray,
                      outside_p2: np.ndarray, tolerance: float,
                      time_limit: float, enforce_guard: bool = True,
                      method: str = "highs",
                      objective_hand_weights: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """Exact finite-menu LP: maximize entry value, enforce B's per-hand bound.

    z[a,b] is bounded above by each menu payoff after P1 action a and P2 hand b.
    Maximizing z makes it the minimum over P2's available continuation choices.
    """
    actions, h1_count, h2_count, menu_count = values.shape
    p_count = h1_count * actions
    z_count = actions * h2_count
    nvars = p_count + z_count
    leaf_count = actions * h2_count * menu_count
    mass = chance.sum(axis=0)
    conditional = chance / np.maximum(mass[None, :], 1e-30)

    row_chunks: list[np.ndarray] = []
    col_chunks: list[np.ndarray] = []
    data_chunks: list[np.ndarray] = []
    for a in range(actions):
        coefficients = -(values[a].astype(np.float64, copy=False) *
                         conditional[:, :, None]).transpose(1, 2, 0)
        coefficients = coefficients.reshape(h2_count * menu_count, h1_count)
        local_rows, hands = np.nonzero(coefficients)
        row_chunks.append((a * h2_count * menu_count + local_rows).astype(np.int32))
        col_chunks.append((hands * actions + a).astype(np.int32))
        data_chunks.append(coefficients[local_rows, hands])

    leaf_rows = np.arange(leaf_count, dtype=np.int32)
    action_ids = leaf_rows // (h2_count * menu_count)
    hand2_ids = (leaf_rows // menu_count) % h2_count
    row_chunks.append(leaf_rows)
    col_chunks.append((p_count + action_ids * h2_count + hand2_ids).astype(np.int32))
    data_chunks.append(np.ones(leaf_count, dtype=np.float64))

    guard_count = h2_count if enforce_guard else 0
    if enforce_guard:
        guard_rows = np.repeat(np.arange(h2_count, dtype=np.int32), actions)
        guard_actions = np.tile(np.arange(actions, dtype=np.int32), h2_count)
        row_chunks.append(leaf_count + guard_rows)
        col_chunks.append(p_count + guard_actions * h2_count + guard_rows)
        data_chunks.append(-np.ones(len(guard_rows), dtype=np.float64))

    inequalities = coo_matrix(
        (np.concatenate(data_chunks),
         (np.concatenate(row_chunks), np.concatenate(col_chunks))),
        shape=(leaf_count + guard_count, nvars), dtype=np.float64).tocsr()
    b_ub = np.zeros(leaf_count + guard_count, dtype=np.float64)
    if enforce_guard:
        b_ub[leaf_count:] = outside_p2 + tolerance
    eq_rows = np.repeat(np.arange(h1_count, dtype=np.int32), actions)
    eq_cols = np.arange(p_count, dtype=np.int32)
    equalities = coo_matrix(
        (np.ones(p_count, dtype=np.float64), (eq_rows, eq_cols)),
        shape=(h1_count, nvars)).tocsr()
    if objective_hand_weights is None:
        objective_weights = mass / mass.sum()
    else:
        objective_weights = np.asarray(objective_hand_weights, dtype=np.float64)
        if (objective_weights.shape != (h2_count,)
                or not np.all(np.isfinite(objective_weights))
                or np.any(objective_weights < 0)
                or objective_weights.sum() <= 0):
            raise ValueError("objective_hand_weights must be nonnegative hand weights")
        objective_weights = objective_weights / objective_weights.sum()
    objective = np.zeros(nvars, dtype=np.float64)
    objective[p_count:] = -np.tile(objective_weights, actions)
    built_seconds = time.monotonic()
    result = linprog(
        objective, A_ub=inequalities, b_ub=b_ub,
        A_eq=equalities, b_eq=np.ones(h1_count),
        bounds=[(0.0, 1.0)] * p_count + [(-1.0, 1.0)] * z_count,
        method=method, options={"time_limit": time_limit})
    if not result.success:
        raise RuntimeError(f"HiGHS failed: status={result.status}, {result.message}")
    policy = result.x[:p_count].reshape(h1_count, actions)
    details = {
        "lp_objective_p1": float(-result.fun),
        "iterations": int(result.nit),
        "solver_message": str(result.message),
        "lp_seconds": time.monotonic() - built_seconds,
        "inequality_rows": int(inequalities.shape[0]),
        "nonzeros": int(inequalities.nnz),
        "enforce_guard": enforce_guard,
        "method": method,
    }
    return policy, details


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iteration", type=int, default=4)
    parser.add_argument("--root", type=int, nargs=2)
    parser.add_argument("--root-limit", type=int)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--end-index", type=int)
    parser.add_argument("--guard-tolerance", type=float, default=1e-6)
    parser.add_argument("--lp-time-limit", type=float, default=900)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    source_summary = json.loads((args.source / f"iteration_{args.iteration:02d}" /
                                 "summary.json").read_text(encoding="utf-8"))
    menu = source_summary["menu"]
    panel = [(int(item["c"]), int(item["r"])) for item in
             json.loads(runner.PANEL_PATH.read_text(encoding="utf-8"))
             ["panels"]["100"]["roots"]]
    if args.root is not None:
        roots = [tuple(args.root)]
        if roots[0] not in panel:
            raise ValueError(f"Root {roots[0]} is not in the saved panel")
        artifact_suffix = f"c{roots[0][0]:02d}_r{roots[0][1]:02d}"
    else:
        end = args.end_index if args.end_index is not None else len(panel)
        roots = panel[args.start_index:end]
        if args.root_limit is not None:
            roots = roots[:args.root_limit]
        artifact_suffix = f"{args.start_index:03d}_{end:03d}"
    if not roots:
        raise ValueError("No roots selected")
    opening = np.load(runner.P22_PATH)
    base, spec = load_policy(str(runner.B_PATH))
    br = BatchedLimitedBestResponse(base, depth=1)
    deal = np.asarray([
        [adjustment_factor(spec, (), h0) * adjustment_factor(spec, h0, h1)
         for h1 in br.hands] for h0 in br.hands], dtype=np.float64)
    truth = np.stack(br.truth)
    save_json(args.out / f"manifest_{artifact_suffix}.json", {
        "source": str(args.source), "source_iteration": args.iteration,
        "menu": menu, "roots": roots, "guard_tolerance": args.guard_tolerance,
        "objective": "maximize worst entered P1 value subject to each P2 hand bound",
        "created_utc": datetime.now(timezone.utc).isoformat(),
    })
    summaries = []
    for index, (c, r) in enumerate(roots, 1):
        started = time.monotonic()
        root_dir = args.source / "roots" / f"c{c:02d}_r{r:02d}"
        actions = runner.action_list(r, br.k)
        call = np.empty_like(np.load(root_dir / "column_B.npy", mmap_mode="r"))
        for ai, action in enumerate(actions):
            if ai == 0:
                call[ai] = np.where(truth[r], -1.0, 1.0)
            else:
                call[ai] = np.where(truth[action], 1.0, -1.0)
        values = np.stack([
            call if name == "Call" else np.load(
                root_dir / f"column_{name}{'_first_only' if runner.responder_first_only(name) else ''}.npy",
                mmap_mode="r") for name in menu], axis=-1)
        chance = deal * opening[:, c, None]
        blueprint = np.asarray(
            br._probs((1 << c) | (1 << r))[:, runner.action_columns(actions)],
            dtype=np.float64)
        blueprint /= np.maximum(blueprint.sum(axis=1, keepdims=True), 1e-30)
        outside = runner.root_outside(values, chance, blueprint)
        previous = np.load(root_dir / f"policy_P{args.iteration:02d}.npy")
        candidate, lp = solve_constrained(
            values, chance, outside, args.guard_tolerance, args.lp_time_limit)
        mass = chance.sum(axis=0)
        active = mass > 1e-15
        for row in (blueprint, previous, candidate):
            if not np.allclose(row.sum(axis=1), 1.0, atol=1e-5):
                raise AssertionError("Policy row does not sum to one")
        entered_b = entered_values(values, chance, blueprint)
        entered_previous = entered_values(values, chance, previous)
        entered_candidate = entered_values(values, chance, candidate)
        if np.max(np.abs(entered_b[active] + outside[active])) > 1e-6:
            raise AssertionError("Reference and B entered values disagree")
        gap = -entered_candidate[active] - outside[active]
        if gap.max(initial=-np.inf) > args.guard_tolerance + 1e-5:
            raise AssertionError(f"LP candidate violates estimated guard: {gap.max()}")
        out_dir = args.out / "roots" / f"c{c:02d}_r{r:02d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_dir / "policy_guard_objective.npy", candidate.astype(np.float32))
        weighted = lambda x: float(np.dot(x, mass) / mass.sum())
        summary = {
            "root": [c, r], "actions": len(actions), "menu": menu,
            "weighted_entered_p1_B": weighted(entered_b),
            "weighted_entered_p1_previous": weighted(entered_previous),
            "weighted_entered_p1_candidate": weighted(entered_candidate),
            "candidate_guard_max_p2_gain": float(gap.max(initial=0.0)),
            "candidate_guard_violations_gt_1e_5": int(np.count_nonzero(gap > 1e-5)),
            "mean_tv_candidate_vs_previous": float(
                0.5 * np.abs(candidate - previous).sum(axis=1).mean()),
            "elapsed_seconds": time.monotonic() - started,
            **lp,
        }
        summaries.append(summary)
        save_json(args.out / f"summary_{artifact_suffix}.json", {"completed_roots": index,
                                             "total_roots": len(roots),
                                             "roots": summaries})
        print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
