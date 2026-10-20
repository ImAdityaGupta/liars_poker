"""Paired whole-game value difference from resolving the first 60+ decision vs J.

The policies are identical before the candidate's first decision at claim ID
60 or later. Sample that prefix once, then enumerate the short continuation
exactly for the same dealt hands under snapshot and locally resolved play.
The zero-valued no-trigger games remain in the full-game difference estimate.
"""
from __future__ import annotations

import argparse
from collections import Counter, OrderedDict
from datetime import datetime, timezone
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

from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse  # noqa: E402
from liars_poker.infoset import CALL  # noqa: E402
from liars_poker.serialization import load_policy  # noqa: E402
from scripts.run_cfr69_late_resolve_pilot import (  # noqa: E402
    FixedLatePolicy, LateCFRPlus, deal_distribution, root_posterior, sample_action,
)


def utc():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(path.suffix + ".tmp")
    staged.write_text(json.dumps(value, indent=2), encoding="utf-8")
    staged.replace(path)


def append_jsonl(path: Path, value):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value) + "\n")


def policy_hash(directory: Path):
    digest = hashlib.sha256()
    for name in ("metadata.json", "blobs.npz"):
        digest.update((directory / name).read_bytes())
    return digest.hexdigest()


def first_candidate_late_decision(base_br, j_br, hands, candidate_seat, rng, cutoff):
    history = 0
    for _ in range(base_br.k + 1):
        actor = history.bit_count() & 1
        if actor == candidate_seat and history.bit_length() - 1 >= cutoff:
            return history
        policy = base_br if actor == candidate_seat else j_br
        actions = policy._actions(history)
        row = policy._probs(history)[hands[actor]]
        action = sample_action(row, actions, float(rng.random()))
        if action == CALL:
            return None
        history |= 1 << action
    raise RuntimeError("Game exceeded its claim count")


class RootCache:
    def __init__(self, base_br, iterations, max_roots):
        self.base_br = base_br
        self.iterations = iterations
        self.max_roots = max_roots
        self.rows: OrderedDict[int, FixedLatePolicy] = OrderedDict()
        self.solves = 0
        self.solve_s = 0.0
        self.solve_by_claim = Counter()

    def get(self, root):
        fixed = self.rows.get(root)
        if fixed is not None:
            self.rows.move_to_end(root)
            return fixed, False
        started = time.perf_counter()
        posterior = root_posterior(self.base_br, root)
        strategy = LateCFRPlus(self.base_br, root, posterior).solve(self.iterations)
        fixed = FixedLatePolicy(self.base_br, root, strategy)
        elapsed = time.perf_counter() - started
        self.rows[root] = fixed
        while len(self.rows) > self.max_roots:
            self.rows.popitem(last=False)
        self.solves += 1
        self.solve_s += elapsed
        self.solve_by_claim[root.bit_length() - 1] += 1
        return fixed, True


def exact_suffix_difference(base_br, j_br, fixed, root, hands, candidate_seat):
    """Enumerate suffix actions; return candidate-win(resolved) minus baseline."""
    histories = list(fixed._overlay)
    base_br._fetch(histories)
    j_br._fetch(histories)
    values = {}
    for history in sorted(histories, key=int.bit_count, reverse=True):
        actor = history.bit_count() & 1
        claim = history.bit_length() - 1
        actions = base_br._actions(history)
        hand = hands[actor]
        original = base_br._probs(history)[hand]
        resolved = fixed.probabilities_for_hid(history)[hand] if actor == candidate_seat else None
        j_row = j_br._probs(history)[hand] if actor != candidate_seat else None
        truth = bool(base_br.truth[claim][hands[0], hands[1]])
        p0_wins_on_call = truth if actor == 1 else not truth
        candidate_wins_on_call = float(p0_wins_on_call if candidate_seat == 0 else not p0_wins_on_call)
        baseline_value = 0.0
        resolved_value = 0.0
        for action in actions:
            col = 0 if action == CALL else action + 1
            if action == CALL:
                baseline_payoff = resolved_payoff = candidate_wins_on_call
            else:
                baseline_payoff, resolved_payoff = values[history | (1 << action)]
            if actor == candidate_seat:
                baseline_value += float(original[col]) * baseline_payoff
                resolved_value += float(resolved[col]) * resolved_payoff
            else:
                baseline_value += float(j_row[col]) * baseline_payoff
                resolved_value += float(j_row[col]) * resolved_payoff
        values[history] = (baseline_value, resolved_value)
    baseline, resolved = values[root]
    if not (-1e-6 <= baseline <= 1 + 1e-6 and -1e-6 <= resolved <= 1 + 1e-6):
        raise ValueError("Suffix win probability outside [0, 1]")
    return resolved - baseline, baseline, resolved


def summarize(deltas, triggers, cache, started, games):
    values = np.asarray(deltas, dtype=np.float64)
    n = len(values)
    seat_means = values.mean(axis=0)
    combined = values.mean(axis=1)
    half = 1.96 * combined.std(ddof=1) / np.sqrt(n) if n > 1 else None
    elapsed = time.perf_counter() - started
    return {
        "status": "running" if n < games else "complete",
        "games_per_seat": n, "target_games_per_seat": games,
        "elapsed_s": elapsed, "projected_total_s": elapsed * games / n,
        "candidate_win_delta_as_first": float(seat_means[0]),
        "candidate_win_delta_as_second": float(seat_means[1]),
        "candidate_win_delta_both_seats": float(combined.mean()),
        "candidate_win_delta_ci95":
            [float(combined.mean() - half), float(combined.mean() + half)]
            if half is not None else None,
        "trigger_counts_by_seat_and_claim": dict(triggers),
        "unique_roots_solved": cache.solves, "solve_wall_s": cache.solve_s,
        "solves_by_claim": dict(cache.solve_by_claim),
        "updated_utc": utc(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--j", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--games", type=int, default=20000)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--cutoff", type=int, default=60)
    parser.add_argument("--seed", type=int, default=604071)
    parser.add_argument("--cache-roots", type=int, default=5000)
    parser.add_argument("--report-every", type=int, default=1000)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--smoke-root", type=int)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    base_policy, spec = load_policy(str(args.base))
    j_policy, j_spec = load_policy(str(args.j))
    if spec != j_spec:
        raise ValueError("Base and J policies have different game specifications")
    for policy in (base_policy, j_policy):
        policy.device = torch.device(args.device)
        for model in (policy.model_p1, policy.model_p2):
            model.to(policy.device)
        policy.eval()
    base_br = BatchedLimitedBestResponse(base_policy, depth=1, cache_size=30000,
                                         max_batch_histories=128)
    j_br = BatchedLimitedBestResponse(j_policy, depth=1, cache_size=30000,
                                      max_batch_histories=128)
    pairs, probabilities = deal_distribution(spec, base_br.hands)
    cache = RootCache(base_br, args.iterations, args.cache_roots)
    if args.smoke_root is not None:
        hands = tuple(map(int, pairs[0]))
        fixed, _ = cache.get(args.smoke_root)
        for seat in (0, 1):
            delta, baseline, resolved = exact_suffix_difference(
                base_br, j_br, fixed, args.smoke_root, hands, seat)
            print(json.dumps({"event": "smoke", "seat": seat, "history": args.smoke_root,
                              "baseline_tail": baseline, "resolved_tail": resolved,
                              "delta": delta, "solve_s": cache.solve_s}), flush=True)
        return
    atomic_json(args.output / "manifest.json", {
        "base_policy": str(args.base), "base_policy_sha256": policy_hash(args.base),
        "j_policy": str(args.j), "j_policy_sha256": policy_hash(args.j),
        "games_per_seat": args.games, "iterations": args.iterations,
        "cutoff": args.cutoff, "seed": args.seed,
        "method": "sample_prefix_exact_suffix_paired_difference_vs_J",
        "baseline_J_win_rate_reference": 0.5343366886069781,
        "baseline_J_win_rate_reference_ci95": [0.5339479385660924, 0.5347254386478639],
        "created_utc": utc(),
    })
    rng = np.random.default_rng(args.seed)
    deltas = []
    triggers = Counter()
    started = time.perf_counter()
    for game in range(args.games):
        h0, h1 = map(int, pairs[rng.choice(len(pairs), p=probabilities)])
        game_deltas = []
        for seat, hands in ((0, (h0, h1)), (1, (h1, h0))):
            root = first_candidate_late_decision(base_br, j_br, hands, seat,
                                                 rng, args.cutoff)
            if root is None:
                delta = 0.0
            else:
                claim = root.bit_length() - 1
                triggers[f"seat{seat}_claim{claim}"] += 1
                fixed, new = cache.get(root)
                delta, baseline_tail, resolved_tail = exact_suffix_difference(
                    base_br, j_br, fixed, root, hands, seat)
                append_jsonl(args.output / "triggers.jsonl", {
                    "game": game, "seat": seat, "history": root, "last_claim": claim,
                    "candidate_win_delta": delta, "baseline_tail_value": baseline_tail,
                    "resolved_tail_value": resolved_tail, "new_root_solve": new,
                })
                if new:
                    print(json.dumps({"event": "solve", "games": game + 1,
                                      "roots": cache.solves, "claim": claim,
                                      "cumulative_solve_s": round(cache.solve_s, 1)}), flush=True)
            game_deltas.append(delta)
        deltas.append(game_deltas)
        if (game + 1) % args.report_every == 0 or game == 0 or game + 1 == args.games:
            status = summarize(deltas, triggers, cache, started, args.games)
            atomic_json(args.output / "status.json", status)
            print(json.dumps({"event": "progress", "games_per_seat": game + 1,
                              "elapsed_s": round(status["elapsed_s"], 1),
                              "projected_total_s": round(status["projected_total_s"], 1),
                              "delta": status["candidate_win_delta_both_seats"],
                              "ci95": status["candidate_win_delta_ci95"],
                              "triggers": sum(triggers.values()),
                              "solves": cache.solves}), flush=True)


if __name__ == "__main__":
    main()
