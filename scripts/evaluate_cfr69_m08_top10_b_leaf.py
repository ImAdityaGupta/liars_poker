"""Paired M08 evaluation of top-ten P2 search with Call or B leaves.

P2 searches only at its first reply. Subsequent P2 decisions use the same
receding depth-one responder in every arm. The B-leaf arm uses four sampled
blueprint-versus-blueprint continuations per legal private-hand pair after
P1's next raise, with exact Call as a floor at that P2 information set.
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

from liars_poker.serialization import load_policy
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution
from scripts.cfr69_continuation_service import suffix_payoff
from scripts.evaluate_cfr69_nested_first import load_snapshot, sample_opening
from scripts.evaluate_cfr69_selective_two_step import (
    TwoStepOverlay, improved_first_choice, save_choice_cache,
)
from scripts.run_cfr69_guarded_first_response import OverlayResponder
from scripts.run_cfr69_nested_table_first import write_json


class BLeafTwoStep(TwoStepOverlay):
    """Depth-two search with B continuation or exact Call at its horizon."""

    def __init__(self, policy, opening, rows, b_engine, *, reps, batch, seed):
        super().__init__(policy, opening, rows, epsilon=.005)
        self.b_engine = b_engine
        self.reps = reps
        self.batch = batch
        self.rng = np.random.default_rng(seed)
        self.leaf_values: dict[tuple[int, int], float] = {}
        self.leaf_rollout_rows = 0
        self.leaf_rollout_seconds = 0.0

    def _fill_leaves(self, hids: list[int], hand: int) -> None:
        missing = list(dict.fromkeys(h for h in hids if (h, hand) not in self.leaf_values))
        if not missing:
            return
        legal_hands = np.flatnonzero(self.blockers[hand] > 0)
        if not len(legal_hands):
            raise ValueError("P2 hand has no compatible P1 hands")
        leaves_per_batch = max(1, self.batch // (len(legal_hands) * self.reps))
        repeated_hands = np.repeat(legal_hands, self.reps)
        for start in range(0, len(missing), leaves_per_batch):
            chunk = missing[start:start + leaves_per_batch]
            histories = np.asarray([
                [i for i in range(self.k) if (hid >> i) & 1] for hid in chunk
            ], dtype=np.int64)
            if histories.shape[1] != 5:
                raise ValueError("B leaf must follow P1's third claim")
            rows = len(chunk) * len(legal_hands) * self.reps
            batched_histories = np.repeat(histories, len(legal_hands) * self.reps,
                                          axis=0)
            p1_hands = np.tile(repeated_hands, len(chunk))
            p2_hands = np.full(rows, hand, dtype=np.int64)
            draws = self.rng.random((rows, self.k), dtype=np.float32)
            began = time.perf_counter()
            returns = suffix_payoff(self.b_engine, batched_histories,
                                    p1_hands, p2_hands, draws)
            self.leaf_rollout_seconds += time.perf_counter() - began
            self.leaf_rollout_rows += rows
            p1_mean = returns.reshape(len(chunk), len(legal_hands), self.reps).mean(axis=2)
            for hid, values in zip(chunk, p1_mean):
                weights = self.blockers[hand, legal_hands] * self._reach(hid, 1)[legal_hands]
                # The responder maximizes P2 win probability, while suffix_payoff
                # returns signed P1 payoff in [-1, 1].
                self.leaf_values[(hid, hand)] = float(weights @ ((1.0 - values) / 2.0))

    def _depth_one_action_values(self, hid, hand, seat):
        actions, values = super()._depth_one_action_values(hid, hand, seat)
        if seat != 1 or hid.bit_count() != 3:
            return actions, values
        weighted_hands = self.blockers[hand] * self._reach(hid, seat)
        baseline = float(weighted_hands.sum())
        leaves: list[tuple[int, int]] = []
        for index, action in enumerate(actions):
            if action == -1:
                continue
            p1_hid = hid | (1 << action)
            probs = self._probs(p1_hid)
            for reply in self._actions(p1_hid):
                if reply == -1:
                    continue
                mass = float(weighted_hands @ probs[:, reply + 1])
                if mass <= 0 or (baseline > 0 and mass < self.epsilon * baseline):
                    continue
                leaves.append((index, p1_hid | (1 << reply)))
        self._fill_leaves([leaf for _, leaf in leaves], hand)
        for index, leaf in leaves:
            reach = self._reach(leaf, seat)
            call = self._win(leaf, hand, seat, seat, reach)
            values[index] += max(0.0, self.leaf_values[(leaf, hand)] - call)
        return actions, values


def interval(values: np.ndarray) -> list[float]:
    mean = float(values.mean())
    se = float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0
    return [mean - 1.96 * se, mean + 1.96 * se]


def play_batched(engine, h0, h1, claims, draws, response_rows, batch):
    returns = np.empty(len(h0), dtype=np.float32)
    for start in range(0, len(h0), batch):
        stop = min(start + batch, len(h0))
        returns[start:stop] = engine.run(
            h0[start:stop], h1[start:stop], claims[start:stop],
            draws[start:stop], p1_response_rows=response_rows)
    return returns


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--games", type=int, default=512)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--top-raises", type=int, default=10)
    ap.add_argument("--leaf-reps", type=int, default=4)
    ap.add_argument("--leaf-batch", type=int, default=131_072)
    ap.add_argument("--min-opening-mass", type=float, default=.02)
    ap.add_argument("--seed", type=int, default=20261023)
    args = ap.parse_args()
    if min(args.games, args.batch, args.top_raises,
           args.leaf_reps, args.leaf_batch) < 1:
        ap.error("Expected positive budgets")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    base, spec = load_policy(str(args.blueprint))
    base.device = torch.device("cuda")
    base.model_p1.to(base.device)
    base.model_p2.to(base.device)
    base.eval()
    engine = BatchedOpeningRollout(str(args.blueprint), "cuda")
    b_engine = BatchedOpeningRollout(str(args.blueprint), "cuda")
    n, k = len(engine.hands), engine.n_claims
    opening, response_rows = load_snapshot(args.snapshot, n, k)
    pairs, pair_weights = deal_distribution(spec, engine.hands)
    hand_weights = np.bincount(pairs[:, 0], weights=pair_weights, minlength=n)
    opening_mass = hand_weights @ opening
    eligible = set(np.flatnonzero(opening_mass >= args.min_opening_mass).tolist())
    d1 = OverlayResponder(base, opening, response_rows, cache_size=80_000)
    call_d2 = TwoStepOverlay(base, opening, response_rows, epsilon=.005)
    b_d2 = BLeafTwoStep(base, opening, response_rows, b_engine,
                       reps=args.leaf_reps, batch=args.leaf_batch,
                       seed=args.seed + 10_000)
    engine.responder = d1
    engine.batch_responder = True
    engine.responder_history_batch_size = 32
    rng = np.random.default_rng(args.seed)
    dealt = pairs[rng.choice(len(pairs), size=args.games, p=pair_weights)]
    h0, h1 = dealt[:, 0].astype(np.uint8), dealt[:, 1].astype(np.uint8)
    claims = sample_opening(opening, h0, rng.random(args.games))
    draws = rng.random((args.games, k), dtype=np.float32)
    keys = sorted({(int(claim), int(hand)) for claim, hand in zip(claims, h1)
                   if int(claim) in eligible})
    old = play_batched(engine, h0, h1, claims, draws,
                       response_rows, args.batch)
    call_path = args.output / "call_first_choices.npy"
    b_path = args.output / "b_first_choices.npy"
    call_choices = (np.load(call_path) if call_path.exists()
                    else np.full((k, n), -2, dtype=np.int16))
    b_choices = (np.load(b_path) if b_path.exists()
                 else np.full((k, n), -2, dtype=np.int16))
    if call_choices.shape != (k, n) or b_choices.shape != (k, n):
        raise ValueError("Saved choice cache has wrong shape")
    started = time.perf_counter()
    for index, (claim, hand) in enumerate(keys):
        if call_choices[claim, hand] == -2:
            action, _ = improved_first_choice(d1, call_d2, claim, hand,
                                              args.top_raises, 6000)
            call_choices[claim, hand] = action
        if b_choices[claim, hand] == -2:
            action, _ = improved_first_choice(d1, b_d2, claim, hand,
                                              args.top_raises, 6000)
            b_choices[claim, hand] = action
        if (index + 1) % 10 == 0 or index + 1 == len(keys):
            save_choice_cache(call_path, call_choices)
            save_choice_cache(b_path, b_choices)
            progress = {"status": "searching", "states_done": index + 1,
                        "states_total": len(keys),
                        "elapsed_seconds": time.perf_counter() - started,
                        "b_leaf_cache_entries": len(b_d2.leaf_values),
                        "b_leaf_rollout_rows": b_d2.leaf_rollout_rows,
                        "b_leaf_rollout_seconds": b_d2.leaf_rollout_seconds}
            write_json(args.output / "progress.json", progress)
            print(json.dumps(progress), flush=True)
    arm_returns = {"D1": old}
    original = {(claim, hand): int(engine.root_choices[claim, hand])
                for claim, hand in keys}
    for name, choices in (("top10_call", call_choices), ("top10_b_leaf", b_choices)):
        for claim, hand in keys:
            engine.root_choices[claim, hand] = choices[claim, hand]
        arm_returns[name] = play_batched(engine, h0, h1, claims, draws,
                                         response_rows, args.batch)
    for (claim, hand), action in original.items():
        engine.root_choices[claim, hand] = action
    scores = {}
    for name, values in arm_returns.items():
        wins = (1 + values.astype(np.float64)) / 2
        scores[name] = {"p1_win": float(wins.mean()), "p1_win_ci95": interval(wins)}
        if name != "D1":
            scores[name]["paired_p1_change_vs_d1"] = float((wins - (1 + old) / 2).mean())
            scores[name]["paired_change_ci95"] = interval(wins - (1 + old) / 2)
    diff = (arm_returns["top10_b_leaf"] - arm_returns["top10_call"]) / 2
    result = {"target": "M08+B", "games": args.games,
              "top_raises": args.top_raises, "leaf_reps": args.leaf_reps,
              "eligible_claims": sorted(eligible),
              "eligible_opening_mass": float(opening_mass[list(eligible)].sum()),
              "states_searched": len(keys),
              "call_vs_b_changed_choices": int(sum(
                  call_choices[c, h] != b_choices[c, h] for c, h in keys)),
              "scores": scores,
              "b_minus_call_p1_change": float(diff.mean()),
              "b_minus_call_p1_change_ci95": interval(diff),
              "b_leaf_cache_entries": len(b_d2.leaf_values),
              "b_leaf_rollout_rows": b_d2.leaf_rollout_rows,
              "b_leaf_rollout_seconds": b_d2.leaf_rollout_seconds,
              "search_and_eval_seconds": time.perf_counter() - started}
    write_json(args.output / "metrics.json", result)
    write_json(args.output / "progress.json", {"status": "complete", **result})
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
