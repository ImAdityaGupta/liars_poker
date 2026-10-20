"""Fixed-policy, full-continuation CFR+ pilot for sampled 69-claim late roots.

At each sampled public history whose latest claim is >= cutoff, solve the
remaining subgame all the way to terminal calls. Freeze that average strategy
as a sparse overlay on the snapshot, then evaluate the snapshot and overlay
against the repository's depth-one responder conditional on the same root.
"""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor  # noqa: E402
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse  # noqa: E402
from liars_poker.algo.br_limited_dense import LimitedBestResponse  # noqa: E402
from liars_poker.core import possible_starting_hands  # noqa: E402
from liars_poker.infoset import CALL  # noqa: E402
from liars_poker.serialization import load_policy  # noqa: E402


def deal_distribution(spec, hands):
    weights = np.asarray([
        [adjustment_factor(spec, (), first) * adjustment_factor(spec, first, second)
         for second in hands]
        for first in hands
    ], dtype=np.float64)
    pairs = np.argwhere(weights > 0)
    probabilities = weights[pairs[:, 0], pairs[:, 1]]
    probabilities /= probabilities.sum()
    return pairs, probabilities


def sample_action(row, actions, uniform):
    cols = [0 if action == CALL else action + 1 for action in actions]
    probs = np.asarray(row[cols], dtype=np.float64)
    total = probs.sum()
    if total <= 0 or not np.isfinite(total):
        raise ValueError("Policy has no mass on legal actions")
    pick = uniform * total
    idx = min(int(np.searchsorted(np.cumsum(probs), pick, side="right")), len(actions) - 1)
    return actions[idx]


def sample_roots(base_br, games, cutoff, seed):
    spec, hands = base_br.spec, base_br.hands
    pairs, probabilities = deal_distribution(spec, hands)
    rng = np.random.default_rng(seed)
    sampled = rng.choice(len(pairs), size=games, p=probabilities)
    roots: dict[int, int] = {}
    reached = 0
    for pair_idx in sampled:
        h0, h1 = map(int, pairs[pair_idx])
        hand_ids = (h0, h1)
        history = 0
        while True:
            actor = history.bit_count() & 1
            actions = base_br._actions(history)
            row = base_br._probs(history)[hand_ids[actor]]
            action = sample_action(row, actions, float(rng.random()))
            if action == CALL:
                break
            history |= 1 << action
            if history.bit_length() - 1 >= cutoff:
                roots[history] = roots.get(history, 0) + 1
                reached += 1
                break
    return roots, reached


def root_posterior(base_br, root):
    n = base_br.n
    reach = [np.ones(n, dtype=np.float64), np.ones(n, dtype=np.float64)]
    history_claims = [c for c in range(base_br.k) if root & (1 << c)]
    previous = 0
    for claim in history_claims:
        maker = previous.bit_count() & 1
        reach[maker] *= base_br._probs(previous)[:, claim + 1]
        previous |= 1 << claim
    prior = np.asarray([adjustment_factor(base_br.spec, (), hand)
                        for hand in base_br.hands], dtype=np.float64)
    blockers = np.asarray([[adjustment_factor(base_br.spec, a, b)
                            for b in base_br.hands] for a in base_br.hands], dtype=np.float64)
    joint = prior[:, None] * blockers * reach[0][:, None] * reach[1][None, :]
    mass = float(joint.sum())
    if mass <= 0:
        raise ValueError("Sampled root has zero blueprint reach")
    return joint / mass


class LateCFRPlus:
    """CFR+ over the complete suffix after one public history."""

    def __init__(self, base_br, root, posterior):
        self.base_br = base_br
        self.root = int(root)
        self.start_claim = root.bit_length() - 1
        self.claims = tuple(range(self.start_claim + 1, base_br.k))
        self.m = len(self.claims)
        self.H = 1 << self.m
        self.n = base_br.n
        self.root_actor = root.bit_count() & 1
        self.posterior = np.asarray(posterior, dtype=np.float64)
        self.truth = base_br.truth
        self.actions = []
        self.actors = np.empty(self.H, dtype=np.int8)
        self.order = sorted(range(self.H), key=int.bit_count, reverse=True)
        for state in range(self.H):
            last_local = state.bit_length() - 1
            last_claim = self.start_claim if last_local < 0 else self.claims[last_local]
            self.actions.append((CALL, *range(last_claim + 1, base_br.k)))
            self.actors[state] = (self.root_actor + state.bit_count()) & 1
        self.legal_cols = []
        self.uniform = np.zeros((self.H, self.n, self.m + 1), dtype=np.float64)
        for state, actions in enumerate(self.actions):
            cols = tuple(0 if a == CALL else a - self.start_claim for a in actions)
            self.legal_cols.append(cols)
            self.uniform[state][:, cols] = 1.0 / len(cols)
        self.regrets = [np.zeros_like(self.uniform), np.zeros_like(self.uniform)]
        self.strategy = [self.uniform.copy(), self.uniform.copy()]
        self.average_sum = [np.zeros_like(self.uniform), np.zeros_like(self.uniform)]
        self._u0 = {}
        for claim in range(self.start_claim, base_br.k):
            truth = self.truth[claim].astype(bool)
            # P0 wins a true claim when P1 calls, and a false claim when P0 calls.
            self._u0[(claim, 0)] = np.where(truth, -1.0, 1.0)
            self._u0[(claim, 1)] = np.where(truth, 1.0, -1.0)

    def _update_strategy(self, player):
        for state in range(self.H):
            if self.actors[state] != player:
                continue
            cols = self.legal_cols[state]
            positive = np.maximum(self.regrets[player][state][:, cols], 0.0)
            totals = positive.sum(axis=1)
            rows = self.uniform[state][:, cols].copy()
            use = totals > 0
            rows[use] = positive[use] / totals[use, None]
            self.strategy[player][state][:] = 0
            self.strategy[player][state][:, cols] = rows

    def _reach(self):
        reach = [np.ones((self.H, self.n), dtype=np.float64),
                 np.ones((self.H, self.n), dtype=np.float64)]
        for state in range(1, self.H):
            # Claims are strictly increasing, so the predecessor removes the
            # highest claim in this suffix history.
            local = state.bit_length() - 1
            parent = state ^ (1 << local)
            maker = (self.root_actor + parent.bit_count()) & 1
            reach[0][state] = reach[0][parent]
            reach[1][state] = reach[1][parent]
            reach[maker][state] *= self.strategy[maker][parent, :, local + 1]
        return reach

    def _terminal(self, player, claim, caller, opponent_reach):
        utility = self._u0[(claim, caller)]
        if player == 0:
            return (self.posterior * utility) @ opponent_reach
        return (self.posterior.T * (-utility.T)) @ opponent_reach

    def _update_player(self, player, iteration, reaches):
        own, opponent = reaches[player], reaches[1 - player]
        values = np.zeros((self.H, self.n), dtype=np.float64)
        for state in self.order:
            actions = self.actions[state]
            actor = int(self.actors[state])
            if actor == player:
                cols = self.legal_cols[state]
                action_values = np.empty((len(actions), self.n), dtype=np.float64)
                last_claim = self.start_claim if state == 0 else self.claims[state.bit_length() - 1]
                for index, action in enumerate(actions):
                    if action == CALL:
                        action_values[index] = self._terminal(player, last_claim, actor,
                                                              opponent[state])
                    else:
                        local = action - self.start_claim - 1
                        action_values[index] = values[state | (1 << local)]
                sigma = self.strategy[player][state][:, cols].T
                state_value = np.sum(action_values * sigma, axis=0)
                regret_rows = self.regrets[player][state][:, cols]
                regret_rows += (action_values - state_value[None, :]).T
                self.regrets[player][state][:, cols] = np.maximum(regret_rows, 0.0)
                average_rows = self.average_sum[player][state][:, cols]
                average_rows += iteration * own[state, :, None] * sigma.T
                self.average_sum[player][state][:, cols] = average_rows
                values[state] = state_value
            else:
                total = np.zeros(self.n, dtype=np.float64)
                last_claim = self.start_claim if state == 0 else self.claims[state.bit_length() - 1]
                for action in actions:
                    if action == CALL:
                        call_reach = opponent[state] * self.strategy[actor][state, :, 0]
                        total += self._terminal(player, last_claim, actor, call_reach)
                    else:
                        local = action - self.start_claim - 1
                        total += values[state | (1 << local)]
                values[state] = total

    def solve(self, iterations):
        for iteration in range(1, iterations + 1):
            self._update_strategy(0)
            reaches = self._reach()
            self._update_player(0, iteration, reaches)
            self._update_strategy(1)
            reaches = self._reach()
            self._update_player(1, iteration, reaches)
        average = self.uniform.copy()
        for state in range(self.H):
            cols = self.legal_cols[state]
            source = self.average_sum[int(self.actors[state])][state][:, cols]
            totals = source.sum(axis=1)
            rows = self.uniform[state][:, cols].copy()
            use = totals > 0
            rows[use] = source[use] / totals[use, None]
            average[state] = 0
            average[state][:, cols] = rows
            if not np.allclose(average[state].sum(axis=1), 1.0, atol=1e-6):
                raise ValueError("Resolved strategy row does not sum to one")
        return average


class FixedLatePolicy:
    """Sparse fixed continuation overlay with snapshot fallback."""
    def __init__(self, base_br, root, local_strategy):
        self.spec = base_br.spec
        self.rules = base_br.rules
        self.k = base_br.k
        self._base_rows = base_br._probs
        self._overlay = {}
        start = root.bit_length() - 1
        claims = tuple(range(start + 1, self.k))
        for state in range(local_strategy.shape[0]):
            full_hid = root
            for local, claim in enumerate(claims):
                if state & (1 << local):
                    full_hid |= 1 << claim
            row = np.zeros((base_br.n, self.k + 1), dtype=np.float64)
            row[:, 0] = local_strategy[state, :, 0]
            for local, claim in enumerate(claims):
                row[:, claim + 1] = local_strategy[state, :, local + 1]
            self._overlay[full_hid] = row

    def probabilities_for_hid(self, hid):
        row = self._overlay.get(int(hid))
        return row if row is not None else self._base_rows(int(hid))


def play_response_game(br, policy, root, pair, uniforms, seat):
    history = int(root)
    for turn, uniform in enumerate(uniforms):
        actor = history.bit_count() & 1
        if actor == seat:
            action = br._choice(history, int(pair[seat]), seat)
        else:
            actions = br._actions(history)
            row = br._probs(history)[int(pair[actor])]
            action = sample_action(row, actions, float(uniform))
        if action == CALL:
            claim = history.bit_length() - 1
            true = bool(br.truth[claim][int(pair[0]), int(pair[1])])
            p0_wins = true if actor == 1 else not true
            return float(p0_wins if seat == 0 else not p0_wins)
        history |= 1 << action
    raise RuntimeError("Subgame did not terminate within the claim limit")


def paired_evaluation(base_br, root, posterior, resolved_policy, eval_games, seed):
    rng = np.random.default_rng(seed)
    pairs = rng.choice(posterior.size, size=eval_games, p=posterior.ravel())
    hand_pairs = np.column_stack(np.unravel_index(pairs, posterior.shape))
    uniforms = rng.random((eval_games, base_br.k + 1))
    output = {}
    for seat in (0, 1):
        base_response = LimitedBestResponse(base_br.opponent, depth=1)
        solved_response = LimitedBestResponse(resolved_policy, depth=1)
        base_wins, solved_wins = [], []
        for idx, pair in enumerate(hand_pairs):
            base_wins.append(play_response_game(base_response, base_br.opponent,
                                                root, pair, uniforms[idx], seat))
            solved_wins.append(play_response_game(solved_response, resolved_policy,
                                                  root, pair, uniforms[idx], seat))
        base_wins = np.asarray(base_wins, dtype=np.float64)
        solved_wins = np.asarray(solved_wins, dtype=np.float64)
        delta = solved_wins - base_wins
        output[str(seat)] = {
            "snapshot_depth1_win_probability": float(base_wins.mean()),
            "resolved_depth1_win_probability": float(solved_wins.mean()),
            "paired_delta": float(delta.mean()),
            "paired_delta_se": float(delta.std(ddof=1) / np.sqrt(eval_games)),
        }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-games", type=int, default=20000)
    parser.add_argument("--roots", type=int, default=8)
    parser.add_argument("--iterations", type=int, nargs="+", default=[100, 500])
    parser.add_argument("--eval-games", type=int, default=1024)
    parser.add_argument("--cutoff", type=int, default=60)
    parser.add_argument("--seed", type=int, default=604069)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    base, spec = load_policy(str(args.policy))
    base.device = torch.device(args.device)
    for model in (base.model_p1, base.model_p2):
        model.to(base.device)
    base.eval()
    source = BatchedLimitedBestResponse(base, depth=1, cache_size=12000,
                                        max_batch_histories=128)
    root_counts, reached = sample_roots(source, args.sample_games, args.cutoff, args.seed)
    if not root_counts:
        raise RuntimeError("No sampled game reached the requested late cutoff")
    root_ids = list(root_counts)
    weights = np.asarray([root_counts[x] for x in root_ids], dtype=np.float64)
    weights /= weights.sum()
    rng = np.random.default_rng(args.seed + 1)
    selected_positions = rng.choice(len(root_ids), size=min(args.roots, len(root_ids)),
                                    replace=False, p=weights)
    selected = [root_ids[int(i)] for i in selected_positions]
    base_hash = hashlib.sha256()
    policy_dir = args.policy
    for name in ("metadata.json", "blobs.npz"):
        base_hash.update((policy_dir / name).read_bytes())
    output = {
        "base_policy": str(args.policy), "base_policy_sha256": base_hash.hexdigest(),
        "cutoff": args.cutoff, "sample_games": args.sample_games,
        "sampled_trigger_games": reached, "unique_trigger_histories": len(root_counts),
        "selected_root_histories": [
            {"history": int(root), "count": int(root_counts[root]),
             "last_claim": root.bit_length() - 1,
             "acting_seat": root.bit_count() & 1} for root in selected],
        "iterations": args.iterations, "eval_games_per_root_per_seat": args.eval_games,
        "device": args.device, "roots": [],
    }
    policy_bundle = {}
    total_started = time.perf_counter()
    for root_index, root in enumerate(selected):
        posterior = root_posterior(source, root)
        record = output["selected_root_histories"][root_index]
        record["root_posterior_entropy_bits"] = float(
            -np.sum(posterior[posterior > 0] * np.log2(posterior[posterior > 0])))
        budget_results = {}
        for iterations in args.iterations:
            started = time.perf_counter()
            subgame = LateCFRPlus(source, root, posterior)
            strategy = subgame.solve(iterations)
            solve_s = time.perf_counter() - started
            fixed = FixedLatePolicy(source, root, strategy)
            started = time.perf_counter()
            evaluated = paired_evaluation(source, root, posterior, fixed,
                                          args.eval_games,
                                          args.seed + 1009 * (root_index + 1) + iterations)
            eval_s = time.perf_counter() - started
            budget_results[str(iterations)] = {
                "solve_s": solve_s, "evaluation_s": eval_s,
                "conditional_depth1_response": evaluated,
            }
            key = f"root{root_index}_iter{iterations}"
            policy_bundle[key] = strategy.astype(np.float32)
            print(json.dumps({"root": root_index + 1, "roots": len(selected),
                              "last_claim": root.bit_length() - 1,
                              "iterations": iterations, "solve_s": round(solve_s, 2),
                              "eval_s": round(eval_s, 2),
                              "seat0_delta": evaluated["0"]["paired_delta"],
                              "seat1_delta": evaluated["1"]["paired_delta"]}), flush=True)
        output["roots"].append({**record, "budgets": budget_results})
        args.output.parent.mkdir(parents=True, exist_ok=True)
        staged = args.output.with_suffix(".tmp")
        staged.write_text(json.dumps(output, indent=2), encoding="utf-8")
        staged.replace(args.output)
    bundle_path = args.output.with_name(args.output.stem + "_policies.npz")
    np.savez_compressed(bundle_path, **policy_bundle)
    output["policy_bundle"] = str(bundle_path)
    output["elapsed_s"] = time.perf_counter() - total_started
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "policy_bundle": str(bundle_path),
                      "elapsed_s": output["elapsed_s"]}), flush=True)


if __name__ == "__main__":
    main()
