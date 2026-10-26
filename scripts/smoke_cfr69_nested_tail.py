"""Exact-terminal 69-claim smoke for repeated P1 resolving.

The played P1 continuation has no neural/B fallback: every later P1 decision
invokes the same local CFR+ resolver, until a forced terminal call. This is a
restricted-game and cost smoke, not a whole-game policy or safety claim. The
root gadget's opt-out is valued under a separate full uniform-legal reference
continuation; a subsequent policy version should use the previous complete
policy instead.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.serialization import load_policy
from scripts.cfr69_nested_handoff import P1PrefixPolicy, counterfactual_pair_weights
from scripts.run_cfr69_guarded_first_response import root_outside, solve_guarded


def child_counterfactual_chance(chance: np.ndarray, rows: np.ndarray,
                                action_index: int) -> np.ndarray:
    """Update only P1 action reach; no P2 strategy or sampled private hand."""
    weighted = chance * rows[:, action_index, None]
    mass = float(weighted.sum())
    if mass <= 0:
        raise ValueError("The reference assigns zero reach to this raise")
    return weighted / mass


def uniform_reference(hands: int, actions: int) -> np.ndarray:
    out = np.empty((hands, actions), np.float32)
    if actions == 1:
        out[:, 0] = 1
    else:
        out[:, 0] = .5
        out[:, 1:] = .5 / (actions - 1)
    return out


class NestedTailSmoke:
    """Resolve all P1 turns in a short terminal suffix; retain no root table."""

    def __init__(self, truth: np.ndarray, *, iterations: int = 100,
                 descendant_iterations: int | None = None,
                 max_resolves: int = 1000, device: str = "cpu"):
        if truth.ndim != 3 or truth.shape[1] != truth.shape[2]:
            raise ValueError("Expected truth[claim, P1 hand, P2 hand]")
        self.truth = truth
        self.k, self.n, _ = truth.shape
        self.iterations = iterations
        self.descendant_iterations = (iterations if descendant_iterations is None
                                      else descendant_iterations)
        self.max_resolves = max_resolves
        self.device = device
        self.resolves = 0
        self.cfr_seconds = 0.0
        self.max_public_depth = 0
        self.forced_calls = 0
        self.rows_visited = 0
        self.reference_nodes = 0
        self.reference_seconds = 0.0
        self.root_records: list[dict] = []

    def p1_call(self, claim: int) -> np.ndarray:
        return np.where(self.truth[claim], -1.0, 1.0).astype(np.float32)

    def p2_call(self, claim: int) -> np.ndarray:
        return -self.p1_call(claim)

    def uniform_reference_values(self, history: tuple[int, ...],
                                 chance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact restricted-menu continuation of the uniform reference."""
        self.reference_nodes += 1
        last = history[-1]
        actions = [-1, *range(last + 1, self.k)]
        ref = uniform_reference(self.n, len(actions))
        values = np.empty((len(actions), self.n, self.n, 3), np.float32)
        values[0] = self.p1_call(last)[:, :, None]
        for ai, claim in enumerate(actions[1:], 1):
            values[ai, :, :, 0] = self.p2_call(claim)
            if claim == self.k - 1:
                values[ai, :, :, 1:] = values[ai, :, :, 0, None]
            else:
                # Uniform reference rows are identical for all P1 hands, so
                # conditioning on any reference raise leaves P1 reach unchanged.
                _, child_pair = self.uniform_reference_values(
                    (*history, claim, claim + 1), chance)
                values[ai, :, :, 1] = child_pair
                values[ai, :, :, 2] = self.p1_call(self.k - 1)
        weighted = np.einsum("ha,ahbm,hb->abm", ref, values, chance,
                             optimize=True)
        best = weighted.argmin(axis=2)
        best_one_hot = np.eye(3, dtype=np.float32)[best]
        pair_value = np.einsum("ha,abm,ahbm->hb", ref, best_one_hot, values,
                               optimize=True)
        return values, pair_value

    def solve(self, history: tuple[int, ...], chance: np.ndarray,
              *, is_root: bool = False,
              child_reach_rows: np.ndarray | None = None
              ) -> tuple[np.ndarray, np.ndarray]:
        if not history or len(history) % 2 or any(
                a >= b for a, b in zip(history, history[1:])):
            raise ValueError("Expected increasing history at a P1 decision")
        if chance.shape != (self.n, self.n) or not np.isclose(chance.sum(), 1):
            raise ValueError("Expected normalized hand-pair counterfactual reach")
        self.max_public_depth = max(self.max_public_depth, len(history))
        last = history[-1]
        if last == self.k - 1:
            self.forced_calls += 1
            rows = np.ones((self.n, 1), np.float32)
            return rows, self.p1_call(last)
        self.resolves += 1
        if self.resolves > self.max_resolves:
            raise RuntimeError(f"Nested solve exceeded {self.max_resolves} roots")
        actions = [-1, *range(last + 1, self.k)]
        reference = uniform_reference(self.n, len(actions))
        parent_for_child = (reference if child_reach_rows is None
                            else np.asarray(child_reach_rows, np.float32))
        if parent_for_child.shape != reference.shape or not np.allclose(
                parent_for_child.sum(axis=1), 1, atol=1e-5):
            raise ValueError("Invalid provisional parent rows")
        began_reference = time.perf_counter()
        reference_values, _ = self.uniform_reference_values(history, chance)
        self.reference_seconds += time.perf_counter() - began_reference
        outside = root_outside(reference_values, chance, reference)
        values = np.empty((len(actions), self.n, self.n, 3), np.float32)
        values[0] = self.p1_call(last)[:, :, None]
        self.rows_visited += len(actions) * self.n * self.n

        for ai, claim in enumerate(actions[1:], 1):
            immediate = self.p2_call(claim)
            values[ai, :, :, 0] = immediate
            if claim == self.k - 1:
                values[ai, :, :, 1:] = immediate[:, :, None]
                continue
            # The provisional parent policy supplies the child's P1 reach.
            # A future iteration must refresh this after the parent changes.
            child_chance = child_counterfactual_chance(
                chance, parent_for_child, ai)
            child_history = (*history, claim, claim + 1)
            child_rows, child_value = self.solve(child_history, child_chance)
            values[ai, :, :, 1] = child_value
            # The second adversary option jumps to the final claim. P1 must call.
            values[ai, :, :, 2] = self.p1_call(self.k - 1)
        began_cfr = time.perf_counter()
        cfr_steps = self.iterations if is_root else self.descendant_iterations
        rows, entry, p2_menu = solve_guarded(
            values, chance, reference, outside,
            iterations=cfr_steps, device=self.device)
        self.cfr_seconds += time.perf_counter() - began_cfr
        # Pairwise continuation against the local restricted-game P2 policy.
        pair_value = np.einsum("ha,abm,ahbm->hb", rows, p2_menu, values,
                               optimize=True)
        if is_root:
            self.root_records.append({
                "history": history, "actions": actions,
                "chance_mass_by_p1_hand": chance.sum(axis=1).tolist(),
                "mean_guard_entry": float(np.average(entry[:, 0],
                    weights=chance.sum(axis=0))),
                "mean_action_tv_from_reference": float(np.average(
                    .5 * np.abs(rows - reference).sum(axis=1),
                    weights=chance.sum(axis=1))),
                "p1_policy": rows,
            })
        return rows, pair_value


def run(args: argparse.Namespace) -> dict:
    torch.set_num_threads(1)
    started = time.perf_counter()
    policy, spec = load_policy(str(args.game_source))
    br = BatchedLimitedBestResponse(policy, depth=1)
    truth = np.stack(br.truth)
    prefix = P1PrefixPolicy.from_files(args.early_snapshot / "opening.npy",
                                       args.early_snapshot / "response.npy")
    history = tuple(args.history)
    chance, reach = counterfactual_pair_weights(spec, br.hands, prefix, history)
    setup_seconds = time.perf_counter() - started
    resolver = NestedTailSmoke(truth, iterations=args.iterations,
                               descendant_iterations=args.descendant_iterations,
                               max_resolves=args.max_resolves, device=args.device)
    began = time.perf_counter()
    rows, pair_value = resolver.solve(history, chance, is_root=True)
    solve_seconds = time.perf_counter() - began
    first_cfr_seconds = resolver.cfr_seconds
    first_resolves = resolver.resolves
    record = resolver.root_records[0]
    refresh = None
    if args.refresh_root:
        before = resolver.resolves
        began_refresh = time.perf_counter()
        refreshed_rows, refreshed_value = resolver.solve(
            history, chance, is_root=True, child_reach_rows=rows)
        refresh = {
            "seconds": time.perf_counter() - began_refresh,
            "resolves": resolver.resolves - before,
            "mean_policy_tv": float(np.average(
                .5 * np.abs(rows - refreshed_rows).sum(axis=1),
                weights=chance.sum(axis=1))),
            "restricted_value_change": float((chance *
                (refreshed_value - pair_value)).sum()),
        }
        rows = refreshed_rows
    follow_up = None
    if args.follow_one and history[-1] + 2 < resolver.k:
        claim = history[-1] + 1
        provisional = child_counterfactual_chance(
            chance, uniform_reference(resolver.n, len(record["actions"])), 1)
        actual = child_counterfactual_chance(chance, rows, 1)
        child_history = (*history, claim, claim + 1)
        before = resolver.resolves
        began_follow = time.perf_counter()
        child_rows, _ = resolver.solve(child_history, actual, is_root=True)
        follow_up = {
            "history": child_history,
            "seconds": time.perf_counter() - began_follow,
            "resolves": resolver.resolves - before,
            "p1_hand_range_tv_vs_provisional": float(
                .5 * np.abs(actual.sum(axis=1) - provisional.sum(axis=1)).sum()),
            "max_row_sum_error": float(np.abs(child_rows.sum(axis=1) - 1).max()),
        }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.output.with_suffix(".rows.npy"), rows)
        np.save(args.output.with_suffix(".chance.npy"), chance)
    return {
        "history": history, "actions": record["actions"],
        "game_claims": resolver.k, "private_hands": resolver.n,
        "counterfactual_root_reach": reach,
        "supported_pairs": int(np.count_nonzero(chance)),
        "setup_seconds": setup_seconds,
        "total_nested_seconds": solve_seconds,
        "cfr_seconds": first_cfr_seconds,
        "continuation_and_tensor_seconds": solve_seconds - first_cfr_seconds,
        "resolves": first_resolves,
        "forced_terminal_calls": resolver.forced_calls,
        "max_public_history_length": resolver.max_public_depth,
        "tensor_rows_visited": resolver.rows_visited,
        "cfr_iterations_per_root": args.iterations,
        "cfr_iterations_per_descendant": resolver.descendant_iterations,
        "mean_guard_entry": record["mean_guard_entry"],
        "mean_action_tv_from_reference": record["mean_action_tv_from_reference"],
        "mean_restricted_value": float((chance * pair_value).sum()),
        "no_p1_blueprint_continuation": True,
        "reference": "uniform legal response; bootstrap smoke only",
        "p2_options": ["Call", "raise to next claim", "raise to final claim"],
        "root_action_probability_mean": rows.mean(axis=0).tolist(),
        "reference_nodes_total": resolver.reference_nodes,
        "reference_seconds_total": resolver.reference_seconds,
        "root_refresh": refresh,
        "follow_up_actual_reach": follow_up,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game-source", type=Path, default=Path(
        "artifacts/cfr69_opening_rollout_bench_20261020/base_policy"),
        help="Only supplies 69-claim game rules, hands, and truth; no policy actions")
    parser.add_argument("--early-snapshot", type=Path, default=Path(
        "artifacts/cfr69_nested_meta_20261021/solve_m08/snapshot_04000"))
    parser.add_argument("--history", type=int, nargs="+", default=[10, 11, 26, 62])
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--descendant-iterations", type=int,
                        help="CFR+ updates at hypothetical descendant roots; default matches --iterations")
    parser.add_argument("--max-resolves", type=int, default=1000)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--follow-one", action="store_true",
                        help="Resolve again after the first raise and P2's next raise, using the new P1 reach")
    parser.add_argument("--refresh-root", action="store_true",
                        help="Rebuild root continuations using the initially solved P1 rows")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run(args)
    data = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(data, encoding="utf-8")
    print(data, flush=True)


if __name__ == "__main__":
    main()
