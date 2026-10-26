"""Exact-payoff one-P1-decision Call-horizon LP with a per-P2-hand guard.

The local game includes P1's current Call/raise and P2's next Call/raise.
After a P2 raise, P1 is forced to Call in this *model*. The returned strategy
is a policy at the current P1 information sets, not a full-game safety claim.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def p2_hand_values(rows: np.ndarray, chance: np.ndarray,
                   truth: np.ndarray, last: int) -> np.ndarray:
    """P1 values versus each P2 hand's best one-reply action, before P2 reach."""
    k, n, _ = truth.shape
    signs = 2.0 * truth.astype(np.float64) - 1.0
    out = (chance * rows[:, 0, None] * -signs[last]).sum(axis=0)
    for ai, claim in enumerate(range(last + 1, k), 1):
        weighted = chance * rows[:, ai, None]
        options = [(weighted * signs[claim]).sum(axis=0)]
        options.extend((weighted * -signs[reply]).sum(axis=0)
                       for reply in range(claim + 1, k))
        out += np.min(options, axis=0)
    return out


def reply_frontier_counts(chance: np.ndarray, truth: np.ndarray,
                          last: int) -> dict:
    """Count undominated P2 raises under the root's supported P1 hands."""
    k, n, _ = truth.shape
    before = after = 0
    for p2_hand in range(n):
        support = chance[:, p2_hand] > 0
        if not support.any():
            continue
        patterns = truth[:, support, p2_hand]
        dominates = np.all(patterns[:, None, :] >= patterns[None, :, :], axis=2)
        strictly_better = dominates & ~dominates.T
        same = dominates & dominates.T
        better_or_first = strictly_better | (same &
            (np.arange(k)[:, None] < np.arange(k)[None, :]))
        for claim in range(last + 1, k):
            options = np.arange(claim + 1, k)
            before += len(options)
            if len(options):
                after += int((~better_or_first[np.ix_(options, options)].any(axis=0)).sum())
    return {"raise_reply_constraints_before": before,
            "raise_reply_constraints_after": after,
            "fraction_retained": after / before if before else 0.}


def solve_call_horizon(chance: np.ndarray, truth: np.ndarray, last: int,
                       reference: np.ndarray, *, guarded: bool = True,
                       method: str = "highs-ds", time_limit: float = 180.) -> tuple[np.ndarray, dict]:
    """Maximin P1 response with optional per-P2-hand no-worse-than-reference guard."""
    k, n, n2 = truth.shape
    if n != n2 or chance.shape != (n, n) or not 0 <= last < k:
        raise ValueError("Invalid hand or claim dimensions")
    actions = k - last  # Call plus each higher claim.
    if reference.shape != (n, actions):
        raise ValueError("Reference must use local [Call, higher claims] actions")
    if not np.allclose(reference.sum(axis=1), 1., atol=1e-5):
        raise ValueError("Reference rows must sum to one")
    if not np.isclose(chance.sum(), 1., atol=1e-5):
        raise ValueError("Expected normalized counterfactual hand-pair reach")
    if actions == 1:
        return np.ones((n, 1), np.float64), {"lp_seconds": 0., "status": "forced_call"}

    began = time.perf_counter()
    signs = 2.0 * truth.astype(np.float64) - 1.0
    hand_mass = chance.sum(axis=0)
    conditional = np.divide(chance, hand_mass[None, :],
                            out=np.zeros_like(chance), where=hand_mass[None, :] > 0)
    nx = actions * n  # x[action, P1 hand]
    nz = (actions - 1) * n  # z[raised action, P2 hand]
    nvar = nx + nz
    objective = np.zeros(nvar, np.float64)
    objective[:n] = -(chance * -signs[last]).sum(axis=1)
    objective[nx:] = -np.tile(hand_mass, actions - 1)

    pieces = []
    for ai, claim in enumerate(range(last + 1, k), 1):
        replies = [-1, *range(claim + 1, k)]
        reply_count = len(replies)
        # One constraint per (P1 raise, P2 reply, P2 hand).
        payoffs = np.empty((reply_count, n, n), np.float64)  # [reply, P2, P1]
        payoffs[0] = signs[claim].T  # P2 calls P1's claim.
        for ri, reply in enumerate(replies[1:], 1):
            payoffs[ri] = -signs[reply].T  # P1 calls P2's claim.
        block = sparse.coo_matrix(
            sparse.csr_matrix((-payoffs * conditional.T[None]).reshape(-1, n)))
        y_rows = np.arange(reply_count * n)
        rows = np.concatenate((block.row, y_rows))
        cols = np.concatenate((block.col + ai * n,
                               nx + (ai - 1) * n + np.tile(np.arange(n), reply_count)))
        data = np.concatenate((block.data, np.ones(reply_count * n)))
        pieces.append(sparse.csr_matrix((data, (rows, cols)),
                                        shape=(reply_count * n, nvar)))
    constraints = sparse.vstack(pieces, format="csr")
    rhs = np.zeros(constraints.shape[0], np.float64)
    baseline = p2_hand_values(reference, conditional, truth, last)
    active = hand_mass > 0
    if guarded:
        # -direct_call(x) - sum_a z[a, P2 hand] <= -baseline[P2 hand].
        g_rows = np.flatnonzero(active)
        call_coeff = sparse.csr_matrix(np.stack([
            -conditional[:, hand] * -signs[last, :, hand] for hand in g_rows]))
        guard_x = sparse.hstack((call_coeff,
                                sparse.csr_matrix((len(g_rows), nx - n))), format="csr")
        zrow = np.repeat(np.arange(len(g_rows)), actions - 1)
        zcol = (np.tile(g_rows, actions - 1).reshape(actions - 1, len(g_rows))
                + n * np.arange(actions - 1)[:, None]).T.reshape(-1)
        guard_z = sparse.csr_matrix((-np.ones(len(zrow)), (zrow, zcol)),
                                    shape=(len(g_rows), nz))
        constraints = sparse.vstack((constraints,
                                     sparse.hstack((guard_x, guard_z), format="csr")),
                                    format="csr")
        rhs = np.concatenate((rhs, -baseline[g_rows] + 1e-9))

    eq_rows = np.repeat(np.arange(n), actions)
    eq_cols = (np.arange(actions)[None, :] * n +
               np.arange(n)[:, None]).reshape(-1)
    equalities = sparse.csr_matrix((np.ones(n * actions), (eq_rows, eq_cols)),
                                   shape=(n, nvar))
    # B must be feasible by construction; check an explicit witness before
    # trusting any LP failure or interpreting its optimum.
    witness_z = np.empty(nz, np.float64)
    for ai, claim in enumerate(range(last + 1, k), 1):
        weighted = conditional * reference[:, ai, None]
        options = [(weighted * signs[claim]).sum(axis=0)]
        options.extend((weighted * -signs[reply]).sum(axis=0)
                       for reply in range(claim + 1, k))
        witness_z[(ai - 1) * n:ai * n] = np.min(options, axis=0)
    witness = np.concatenate((reference.T.reshape(-1), witness_z))
    witness_violation = float(np.max(constraints @ witness - rhs))
    witness_eq_error = float(np.max(np.abs(equalities @ witness - 1.)))
    if witness_violation > 1e-7:
        raise AssertionError(f"B witness violates LP by {witness_violation}")
    result = linprog(objective, A_ub=constraints, b_ub=rhs,
                     A_eq=equalities, b_eq=np.ones(n),
                     bounds=[(0., 1.)] * nx + [(-1., 1.)] * nz,
                     method=method, options={"time_limit": time_limit})
    if not result.success:
        raise RuntimeError(f"Call-horizon LP failed: {result.status} {result.message}; "
                           f"B witness max violation={witness_violation:.3g}, "
                           f"eq error={witness_eq_error:.3g}, "
                           f"min hand mass={hand_mass[active].min():.3g}, "
                           f"max hand mass={hand_mass.max():.3g}, "
                           f"min witness z={witness_z.min():.3g}")
    policy = result.x[:nx].reshape(actions, n).T
    new_value = p2_hand_values(policy, conditional, truth, last)
    gap = new_value - baseline
    if guarded and np.min(gap[active]) < -2e-6:
        raise AssertionError(f"Per-hand guard violated: {np.min(gap[active])}")
    return policy, {"lp_seconds": time.perf_counter() - began,
                    "variables": nvar, "inequalities": constraints.shape[0],
                    "nonzeros": constraints.nnz, "method": method,
                    "reference_value": float(hand_mass @ baseline),
                    "new_value": float(hand_mass @ new_value),
                    "min_hand_gain": float(np.min(gap[active])),
                    "max_hand_gain": float(np.max(gap[active])),
                    "mean_tv": float(np.average(.5 * np.abs(policy - reference).sum(axis=1),
                                                weights=chance.sum(axis=1)))}


def solve_call_horizon_cuts(chance: np.ndarray, truth: np.ndarray, last: int,
                            reference: np.ndarray, *, guarded: bool = True,
                            method: str = "highs-ds",
                            time_limit: float = 180., max_rounds: int = 30
                            ) -> tuple[np.ndarray, dict]:
    """Same LP, adding P2 reply constraints until all omitted replies are harmless."""
    if not guarded:
        raise ValueError("Cutting-plane solver currently requires the per-hand guard")
    k, n, n2 = truth.shape
    actions = k - last
    if n != n2 or chance.shape != (n, n) or reference.shape != (n, actions):
        raise ValueError("Invalid Call-horizon dimensions")
    if not np.isclose(chance.sum(), 1., atol=1e-5) or not np.allclose(
            reference.sum(axis=1), 1., atol=1e-8):
        raise ValueError("Invalid root reach or reference")
    if actions == 1:
        return np.ones((n, 1)), {"lp_seconds": 0., "status": "forced_call"}
    began = time.perf_counter()
    signs = 2. * truth.astype(np.float64) - 1.
    mass = chance.sum(axis=0)
    cond = np.divide(chance, mass[None], out=np.zeros_like(chance),
                     where=mass[None] > 0)
    nx, nz = actions * n, (actions - 1) * n
    nvar = nx + nz
    objective = np.zeros(nvar)
    objective[:n] = -(chance * -signs[last]).sum(axis=1)
    objective[nx:] = -np.tile(mass, actions - 1)
    active = mass > 0
    baseline = p2_hand_values(reference, cond, truth, last)

    eq_rows = np.repeat(np.arange(n), actions)
    eq_cols = (np.arange(actions)[None, :] * n +
               np.arange(n)[:, None]).reshape(-1)
    equalities = sparse.csr_matrix((np.ones(n * actions), (eq_rows, eq_cols)),
                                   shape=(n, nvar))
    g_rows = np.flatnonzero(active)
    call_coeff = sparse.csr_matrix(np.stack([
        -cond[:, hand] * -signs[last, :, hand] for hand in g_rows]))
    guard_x = sparse.hstack((call_coeff, sparse.csr_matrix((len(g_rows), nx - n))),
                            format="csr")
    zrow = np.repeat(np.arange(len(g_rows)), actions - 1)
    zcol = (g_rows[None, :] + n * np.arange(actions - 1)[:, None]).T.reshape(-1)
    guard_z = sparse.csr_matrix((-np.ones(len(zrow)), (zrow, zcol)),
                                shape=(len(g_rows), nz))
    guard = sparse.hstack((guard_x, guard_z), format="csr")
    guard_rhs = -baseline[g_rows] + 1e-9

    # Every Call is present. Also seed the best reply to B, so the B policy
    # has its true truncated value from the first restricted LP onward.
    cuts: list[list[set[int]]] = []
    for ai, claim in enumerate(range(last + 1, k), 1):
        weighted = cond * reference[:, ai, None]
        replies = [-1, *range(claim + 1, k)]
        values = np.stack([(weighted * (signs[claim] if b == -1
                                         else -signs[b])).sum(axis=0)
                           for b in replies])
        best = np.argmin(values, axis=0)
        cuts.append([{ -1, replies[int(best[hand])] } for hand in range(n)])

    total_added = 0
    ipm_retries = 0

    def valid_solution(res, mat, bound):
        if not res.success or res.x is None:
            return False
        tolerance = 2e-6
        return (float(np.max(mat @ res.x - bound)) <= tolerance and
                float(np.max(np.abs(equalities @ res.x - 1.))) <= tolerance and
                float(np.min(res.x[:nx])) >= -tolerance and
                float(np.max(res.x[:nx])) <= 1. + tolerance and
                float(np.min(res.x[nx:])) >= -1. - tolerance and
                float(np.max(res.x[nx:])) <= 1. + tolerance)

    for round_index in range(1, max_rounds + 1):
        pieces = []
        for ai, claim in enumerate(range(last + 1, k), 1):
            entries = [(hand, reply) for hand in range(n)
                       for reply in sorted(cuts[ai - 1][hand])]
            hands = np.fromiter((hand for hand, _ in entries), np.int64)
            replies = np.fromiter((reply for _, reply in entries), np.int64)
            pay = np.empty((len(entries), n), np.float64)
            called = replies == -1
            pay[called] = signs[claim].T[hands[called]]
            pay[~called] = -signs[replies[~called], :, hands[~called]]
            block = sparse.coo_matrix(sparse.csr_matrix(
                -pay * cond[:, hands].T))
            row = np.concatenate((block.row, np.arange(len(entries))))
            col = np.concatenate((block.col + ai * n,
                                  nx + (ai - 1) * n + hands))
            data = np.concatenate((block.data, np.ones(len(entries))))
            pieces.append(sparse.csr_matrix((data, (row, col)),
                                            shape=(len(entries), nvar)))
        reply_matrix = sparse.vstack(pieces, format="csr")
        constraints = sparse.vstack((reply_matrix, guard), format="csr")
        rhs = np.concatenate((np.zeros(reply_matrix.shape[0]), guard_rhs))
        result = linprog(objective, A_ub=constraints, b_ub=rhs,
                         A_eq=equalities, b_eq=np.ones(n),
                         bounds=[(0., 1.)] * nx + [(-1., 1.)] * nz,
                         method=method, options={"time_limit": time_limit})
        if not valid_solution(result, constraints, rhs) and method != "highs-ipm":
            ipm_retries += 1
            result = linprog(objective, A_ub=constraints, b_ub=rhs,
                             A_eq=equalities, b_eq=np.ones(n),
                             bounds=[(0., 1.)] * nx + [(-1., 1.)] * nz,
                             method="highs-ipm", options={"time_limit": time_limit})
        if not valid_solution(result, constraints, rhs):
            # Rare numerical failures are easiest to resolve with the full LP
            # when the claim is late. Keep B as the exact feasible reference
            # if even that solver cannot certify a legal row.
            if actions <= 10:
                try:
                    fallback, details = solve_call_horizon(
                        chance, truth, last, reference, guarded=True,
                        method="highs-ds", time_limit=time_limit)
                    if (np.min(fallback) >= -1e-7 and
                            np.max(np.abs(fallback.sum(axis=1) - 1.)) <= 1e-6):
                        details["fallback"] = "full_lp"
                        details["cut_rounds"] = round_index
                        return fallback, details
                except (RuntimeError, AssertionError):
                    pass
            return reference.copy(), {
                "lp_seconds": time.perf_counter() - began,
                "variables": nvar, "inequalities": constraints.shape[0],
                "nonzeros": constraints.nnz, "method": method,
                "cut_rounds": round_index, "ipm_retries": ipm_retries,
                "fallback": "reference_after_solver_failure",
                "reference_value": float(mass @ baseline),
                "new_value": float(mass @ baseline),
                "min_hand_gain": 0., "max_hand_gain": 0., "mean_tv": 0.,
            }
        # HiGHS can return tiny negative realization weights even with bounds.
        # Project those numerical residuals, then audit all replies and guards.
        policy = np.clip(result.x[:nx].reshape(actions, n).T, 0., 1.)
        policy /= policy.sum(axis=1, keepdims=True)
        added = 0
        for ai, claim in enumerate(range(last + 1, k), 1):
            weighted = cond * policy[:, ai, None]
            replies = [-1, *range(claim + 1, k)]
            values = np.stack([(weighted * (signs[claim] if b == -1
                                             else -signs[b])).sum(axis=0)
                               for b in replies])
            best_index = np.argmin(values, axis=0)
            true_min = values[best_index, np.arange(n)]
            z = result.x[nx + (ai - 1) * n:nx + ai * n]
            for hand in np.flatnonzero(active & (z > true_min + 1e-7)):
                reply = replies[int(best_index[hand])]
                if reply not in cuts[ai - 1][hand]:
                    cuts[ai - 1][hand].add(reply)
                    added += 1
        total_added += added
        if not added:
            new_value = p2_hand_values(policy, cond, truth, last)
            gap = new_value - baseline
            if np.min(gap[active]) < -2e-6:
                raise AssertionError(f"Cut LP per-hand guard violated: {gap[active].min()}")
            return policy, {"lp_seconds": time.perf_counter() - began,
                            "variables": nvar,
                            "inequalities": constraints.shape[0],
                            "nonzeros": constraints.nnz, "method": method,
                            "cut_rounds": round_index, "cuts_added": total_added,
                            "ipm_retries": ipm_retries,
                            "reference_value": float(mass @ baseline),
                            "new_value": float(mass @ new_value),
                            "min_hand_gain": float(np.min(gap[active])),
                            "max_hand_gain": float(np.max(gap[active])),
                            "mean_tv": float(np.average(
                                .5 * np.abs(policy - reference).sum(axis=1),
                                weights=chance.sum(axis=1)))}
    raise RuntimeError(f"Cut LP did not converge in {max_rounds} rounds")


def main() -> None:
    from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
    from liars_poker.serialization import load_policy
    from scripts.cfr69_nested_handoff import P1PrefixPolicy, counterfactual_pair_weights

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--history", nargs="+", type=int, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--method", default="highs-ds")
    ap.add_argument("--time-limit", type=float, default=180.)
    ap.add_argument("--audit-frontier", action="store_true")
    ap.add_argument("--cutting-plane", action="store_true")
    args = ap.parse_args()
    base, spec = load_policy(str(args.blueprint))
    br = BatchedLimitedBestResponse(base, depth=1)
    truth = np.stack(br.truth)
    prefix = P1PrefixPolicy.from_files(args.snapshot / "opening.npy",
                                       args.snapshot / "response.npy")
    history = tuple(args.history)
    chance, root_reach = counterfactual_pair_weights(spec, br.hands, prefix, history)
    if args.audit_frontier:
        print(json.dumps({"history": history,
                          **reply_frontier_counts(chance, truth, history[-1])}))
        return
    actions = [-1, *range(history[-1] + 1, br.k)]
    cols = [0 if a == -1 else a + 1 for a in actions]
    reference = br._probs(sum(1 << c for c in history))[:, cols].astype(np.float64)
    reference = reference / reference.sum(axis=1, keepdims=True)
    solver = solve_call_horizon_cuts if args.cutting_plane else solve_call_horizon
    policy, metrics = solver(chance, truth, history[-1], reference,
                             method=args.method, time_limit=args.time_limit)
    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "policy.npy", policy)
    metrics.update({"history": history, "counterfactual_root_reach": root_reach})
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
