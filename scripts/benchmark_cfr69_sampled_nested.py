"""Bounded sampled complete-game continuation through an on-demand P1 policy.

The prior policy is M08 for its first two decisions, then a small local CFR+
resolver at every *visited* later P1 decision. Its local value calculation
uses an exact uniform-policy terminal backup, never B actions. This is a
bootstrap and cost smoke, not a strong policy or whole-game safety result.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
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
from scripts.smoke_cfr69_nested_tail import (
    child_counterfactual_chance, uniform_reference,
)

OPTIONS = ("Call", "Next", "Two", "Max")


def p2_raise(claim: int, option: int, k: int) -> int | None:
    if option == 0 or claim == k - 1:
        return None
    if option == 1:
        return claim + 1
    if option == 2:
        return min(claim + 2, k - 1)
    if option == 3:
        return k - 1
    raise ValueError("Invalid opponent option")


def uniform_terminal_backup(truth: np.ndarray) -> np.ndarray:
    """Exact P1 value after a P1 claim, for each fixed P2 option.

    P1 calls with probability .5 at each later turn and otherwise raises
    uniformly. P2 follows the selected option at every later P2 turn.
    Output is [claim, P1 hand, P2 hand, P2 option].
    """
    k, n, _ = truth.shape
    p1_turn = np.empty((k, n, n, len(OPTIONS)), np.float32)
    after_p1 = np.empty_like(p1_turn)
    for claim in range(k - 1, -1, -1):
        call_p1 = np.where(truth[claim], -1.0, 1.0).astype(np.float32)
        if claim == k - 1:
            p1_turn[claim] = call_p1[:, :, None]
        else:
            p1_turn[claim] = (.5 * call_p1[:, :, None]
                              + .5 * after_p1[claim + 1:].sum(axis=0)
                              / (k - claim - 1))
        for option in range(len(OPTIONS)):
            raised = p2_raise(claim, option, k)
            after_p1[claim, :, :, option] = (
                -call_p1 if raised is None else p1_turn[raised, :, :, option])
    return after_p1


class SampledPriorResolver:
    """One transient local-policy cache shared by a rollout batch."""

    def __init__(self, truth: np.ndarray, *, iterations: int, device: str,
                 guarded: bool):
        self.truth = truth
        self.k, self.n, _ = truth.shape
        self.suffix = uniform_terminal_backup(truth)
        self.iterations = iterations
        self.device = device
        self.guarded = guarded
        self.cache: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray]] = {}
        self.cfr_seconds = 0.0
        self.values_seconds = 0.0
        self.cache_hits = 0
        self.entry_sum = 0.0

    def rows(self, history: tuple[int, ...], chance: np.ndarray) -> np.ndarray:
        cached = self.cache.get(history)
        if cached is not None:
            if not np.allclose(cached[1], chance, atol=1e-5):
                raise ValueError("One public history acquired inconsistent P1 reach")
            self.cache_hits += 1
            return cached[0]
        if history[-1] == self.k - 1:
            raise ValueError("Final claim forces P1 call, not a CFR+ query")
        began = time.perf_counter()
        actions = [-1, *range(history[-1] + 1, self.k)]
        reference = uniform_reference(self.n, len(actions))
        values = np.empty((len(actions), self.n, self.n, len(OPTIONS)), np.float32)
        values[0] = np.where(self.truth[history[-1]], -1., 1.)[:, :, None]
        for ai, claim in enumerate(actions[1:], 1):
            values[ai] = self.suffix[claim]
        outside = (root_outside(values, chance, reference) if self.guarded
                   else np.full(self.n, -2.0, np.float32))
        self.values_seconds += time.perf_counter() - began
        began = time.perf_counter()
        rows, entry, _ = solve_guarded(values, chance, reference, outside,
                                       iterations=self.iterations,
                                       device=self.device)
        self.cfr_seconds += time.perf_counter() - began
        self.entry_sum += float(np.average(entry[:, 0],
                                           weights=chance.sum(axis=0)))
        self.cache[history] = (rows, chance.copy())
        return rows


def sample_hand_pairs(chance: np.ndarray, per_p1_hand: int,
                      rng: np.random.Generator) -> np.ndarray:
    pairs = []
    for h1, row in enumerate(chance):
        mass = row.sum()
        if mass <= 0:
            continue
        h2 = rng.choice(len(row), size=per_p1_hand, p=row / mass)
        pairs.extend((h1, int(x)) for x in h2)
    return np.asarray(pairs, dtype=np.int16)


def sampled_leaf_batch(resolver: SampledPriorResolver,
                       root: tuple[int, ...], chance: np.ndarray,
                       claims: list[int], pairs: np.ndarray, reps: int,
                       seed: int) -> dict:
    """Evaluate selected P1 raises with sampled full games under the prior policy."""
    rng = np.random.default_rng(seed)
    h0, h1, opt, action = [], [], [], []
    history: list[tuple[int, ...]] = []
    exact = []
    for claim in claims:
        for option in range(len(OPTIONS)):
            for hand0, hand1 in np.repeat(pairs, reps, axis=0):
                hand0, hand1 = int(hand0), int(hand1)
                h0.append(hand0); h1.append(hand1)
                opt.append(option); action.append(claim)
                p2_claim = p2_raise(claim, option, resolver.k)
                if p2_claim is None:
                    history.append(())
                    exact.append(1.0 if resolver.truth[claim, hand0, hand1]
                                 else -1.0)
                else:
                    history.append((*root, claim, p2_claim))
                    exact.append(np.nan)
    h0 = np.asarray(h0, np.int16)
    h1 = np.asarray(h1, np.int16)
    opt = np.asarray(opt, np.int8)
    action = np.asarray(action, np.int16)
    payoff = np.asarray(exact, np.float32)
    chances: dict[tuple[int, ...], np.ndarray] = {
        h: chance for h in history if h
    }
    visited_p1 = 0
    passes = 0
    began = time.perf_counter()
    while True:
        groups: dict[tuple[int, ...], list[int]] = defaultdict(list)
        for i, h in enumerate(history):
            if h:
                groups[h].append(i)
        if not groups:
            break
        passes += 1
        for h, indices_list in groups.items():
            indices = np.asarray(indices_list, dtype=np.int64)
            last = h[-1]
            visited_p1 += len(indices)
            if last == resolver.k - 1:
                payoff[indices] = np.where(resolver.truth[last, h0[indices],
                                                   h1[indices]], -1.0, 1.0)
                for i in indices:
                    history[i] = ()
                continue
            rows = resolver.rows(h, chances[h])
            cdf = np.cumsum(rows[h0[indices]], axis=1)
            chosen = (cdf < rng.random(len(indices))[:, None]).sum(axis=1)
            for index, ai in zip(indices, chosen):
                index, ai = int(index), int(ai)
                if ai == 0:
                    payoff[index] = (-1.0 if resolver.truth[last,h0[index],h1[index]]
                                     else 1.0)
                    history[index] = ()
                    continue
                raised = last + ai
                p2_claim = p2_raise(raised, int(opt[index]), resolver.k)
                if p2_claim is None:
                    payoff[index] = (1.0 if resolver.truth[raised,h0[index],h1[index]]
                                     else -1.0)
                    history[index] = ()
                else:
                    child = (*h, raised, p2_claim)
                    if child not in chances:
                        chances[child] = child_counterfactual_chance(chances[h], rows, ai)
                    history[index] = child
    if not np.isfinite(payoff).all():
        raise AssertionError("Unfinished continuation payoff")
    cells = []
    for claim in claims:
        for option, name in enumerate(OPTIONS):
            selected = payoff[(action == claim) & (opt == option)]
            cells.append({"claim": claim, "option": name,
                          "mean_p1_payoff": float(selected.mean()),
                          "standard_error": (float(selected.std(ddof=1) /
                                                   np.sqrt(len(selected)))
                                             if len(selected) > 1 else 0.0),
                          "samples": len(selected)})
    return {"sampled_rows": len(payoff), "sampled_p1_visits": visited_p1,
            "passes": passes, "wall_seconds": time.perf_counter() - began,
            "unique_later_resolves": len(resolver.cache),
            "cache_hits": resolver.cache_hits,
            "resolver_cfr_seconds": resolver.cfr_seconds,
            "resolver_value_seconds": resolver.values_seconds,
            "mean_guard_entry": resolver.entry_sum /
                max(1, len(resolver.cache)),
            "cells": cells}


def run(args: argparse.Namespace) -> dict:
    torch.set_num_threads(1)
    policy, spec = load_policy(str(args.game_source))
    br = BatchedLimitedBestResponse(policy, depth=1)
    truth = np.stack(br.truth)
    prefix = P1PrefixPolicy.from_files(args.early_snapshot / "opening.npy",
                                       args.early_snapshot / "response.npy")
    root = tuple(args.history)
    chance, root_reach = counterfactual_pair_weights(spec, br.hands, prefix, root)
    claims = (list(range(root[-1] + 1, len(truth)))
              if args.all_legal_claims else list(args.claims))
    if any(c <= root[-1] or c >= len(truth) for c in claims):
        raise ValueError("Leaf claim must be legal after the selected root")
    resolver = SampledPriorResolver(truth, iterations=args.iterations,
                                    device=args.device, guarded=args.guarded)
    pairs = sample_hand_pairs(chance, args.p2_hands_per_p1, np.random.default_rng(args.seed))
    measurement = sampled_leaf_batch(resolver, root, chance, claims, pairs,
                                     args.reps, args.seed + 1)
    return {"root": root, "root_counterfactual_reach": root_reach,
            "selected_claims": claims, "private_hands": len(br.hands),
            "sampled_hand_pairs": len(pairs), "reps": args.reps,
            "prior_local_cfr_updates": args.iterations,
            "prior_resolver_guarded": args.guarded,
            "uniform_terminal_backup": True,
            "no_B_p1_or_p2_actions": True,
            **measurement}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--game-source", type=Path, default=Path(
        "artifacts/cfr69_opening_rollout_bench_20261020/base_policy"))
    ap.add_argument("--early-snapshot", type=Path, default=Path(
        "artifacts/cfr69_nested_meta_20261021/solve_m08/snapshot_04000"))
    ap.add_argument("--history", type=int, nargs="+", default=[10, 11, 26, 31])
    ap.add_argument("--claims", type=int, nargs="+", default=[32, 45, 60])
    ap.add_argument("--all-legal-claims", action="store_true")
    ap.add_argument("--p2-hands-per-p1", type=int, default=2)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--iterations", type=int, default=20)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--guarded", action="store_true")
    ap.add_argument("--seed", type=int, default=20261022)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    result = run(args)
    data = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(data, encoding="utf-8")
    print(data, flush=True)


if __name__ == "__main__":
    main()
