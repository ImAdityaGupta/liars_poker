"""Whole-game depth-one evaluation of an on-demand late CFR+ policy."""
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
    FixedLatePolicy, LateCFRPlus, root_posterior,
)


def utc():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(path.suffix + ".tmp")
    staged.write_text(json.dumps(value, indent=2), encoding="utf-8")
    staged.replace(path)


def append_jsonl(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value) + "\n")


def estimate(rows):
    values = np.asarray(rows, dtype=np.float64)
    if not len(values):
        return None
    seats = values.mean(axis=0)
    discovered = float(seats.sum() - 1)
    half = (float(1.96 *
                  np.sqrt(values.var(axis=0, ddof=1).sum() / len(values)))
            if len(values) > 1 else None)
    return {"games_per_seat": len(values), "p_first": float(seats[0]),
            "p_second": float(seats[1]), "exploitability_estimate": discovered,
            "low": discovered - half if half is not None else None,
            "high": discovered + half if half is not None else None}


def paired_difference(first, second):
    differences = np.asarray(first, dtype=np.float64) - np.asarray(second, dtype=np.float64)
    center = float(differences.mean(axis=0).sum())
    half = (float(1.96 *
                  np.sqrt(differences.var(axis=0, ddof=1).sum() / len(differences)))
            if len(differences) > 1 else None)
    return {"mean": center, "low": center - half if half is not None else None,
            "high": center + half if half is not None else None}


class OnlineLatePolicy:
    """Resolve the first reached cutoff claim using blueprint root ranges."""

    def __init__(self, blueprint_br, cutoff: int, iterations: int, cache_roots: int):
        self.blueprint_br = blueprint_br
        self.cutoff = cutoff
        self.iterations = iterations
        self.cache_roots = cache_roots
        self.roots: OrderedDict[int, FixedLatePolicy] = OrderedDict()
        self.total_resolves = 0
        self.solve_wall_s = 0.0
        self.solve_by_last_claim = Counter()
        self.solve_wall_by_last_claim = Counter()

    def first_root(self, hid: int) -> int:
        high = hid >> self.cutoff
        if not high:
            raise ValueError("History has no eligible late claim")
        first_high = self.cutoff + ((high & -high).bit_length() - 1)
        return hid & ((1 << (first_high + 1)) - 1)

    def probabilities_for_hid(self, hid: int) -> np.ndarray:
        if hid.bit_length() - 1 < self.cutoff:
            return self.blueprint_br._probs(hid)
        root = self.first_root(hid)
        fixed = self.roots.get(root)
        if fixed is None:
            started = time.perf_counter()
            posterior = root_posterior(self.blueprint_br, root)
            solver = LateCFRPlus(self.blueprint_br, root, posterior)
            strategy = solver.solve(self.iterations)
            fixed = FixedLatePolicy(self.blueprint_br, root, strategy)
            self.roots[root] = fixed
            while len(self.roots) > self.cache_roots:
                self.roots.popitem(last=False)
            elapsed = time.perf_counter() - started
            self.total_resolves += 1
            self.solve_wall_s += elapsed
            last = root.bit_length() - 1
            self.solve_by_last_claim[last] += 1
            self.solve_wall_by_last_claim[last] += elapsed
            print(json.dumps({"event": "resolve", "roots": self.total_resolves,
                              "last_claim": last, "solve_s": round(elapsed, 2),
                              "cumulative_solve_s": round(self.solve_wall_s, 1)}), flush=True)
        else:
            self.roots.move_to_end(root)
        return fixed.probabilities_for_hid(hid)


class OnlineBatchedResponse(BatchedLimitedBestResponse):
    """Use the usual batched blueprint queries, overlaying online solves."""

    def __init__(self, blueprint, blueprint_br, late_policy):
        self.blueprint_br = blueprint_br
        self.late_policy = late_policy
        super().__init__(blueprint, depth=1, cache_size=20_000,
                         max_batch_histories=128)

    def _probs_uncached(self, hid: int) -> np.ndarray:
        return self.late_policy.probabilities_for_hid(hid)

    def _fetch(self, hids: list[int]) -> None:
        todo = [h for h in dict.fromkeys(hids) if h not in self._probs]
        if not todo:
            return
        self.blueprint_br._fetch(todo)
        for hid in todo:
            self._probs.put(hid, self.late_policy.probabilities_for_hid(hid))


def score_game_with_root(solver, hand: int, seat: int, uniforms) -> tuple[float, int | None]:
    """Repository posterior scoring, plus the first actual late public root."""
    history = 0
    first_root = None
    for decision in range(solver.k + 1):
        actor = history.bit_count() & 1
        reach = solver._reach(history, seat)
        belief = solver.blockers[hand] * reach
        mass = float(belief.sum())
        if mass <= 0:
            raise ValueError("Scoring reached an impossible posterior")
        if actor == seat:
            solver._prefetch(history, hand, seat)
            action = solver._choice(history, hand, seat)
            if action == CALL:
                return solver._win(history, hand, seat, seat, reach) / mass, first_root
        else:
            probabilities = solver._probs(history)
            actions = solver._actions(history)
            columns = [0 if action == CALL else action + 1 for action in actions]
            action_mass = belief @ probabilities[:, columns]
            total = float(action_mass.sum())
            pick = min(int(np.searchsorted(np.cumsum(action_mass) / total,
                                           uniforms[decision], side="right")), len(actions) - 1)
            action = actions[pick]
            if action == CALL:
                win = solver._win(history, hand, seat, actor,
                                  reach * probabilities[:, 0]) / float(action_mass[pick])
                return win, first_root
        history |= 1 << action
        if first_root is None and history.bit_length() - 1 >= 60:
            first_root = history
    raise RuntimeError("Game exceeded the number of legal claims")


def summarize(rows, baseline_roots, resolved_roots, late_policy, started, target):
    base = estimate(rows["blueprint"])
    modified = estimate(rows["resolved"])
    delta = paired_difference(rows["resolved"], rows["blueprint"])
    elapsed = time.perf_counter() - started
    by_claim = {}
    for seat in (0, 1):
        for claim in range(60, 69):
            selected = [i for i, root in enumerate(resolved_roots[seat])
                        if root is not None and root.bit_length() - 1 == claim]
            if not selected:
                continue
            same = [i for i in selected if baseline_roots[seat][i] == resolved_roots[seat][i]]
            differences = [rows["resolved"][i][seat] - rows["blueprint"][i][seat]
                           for i in same]
            by_claim[f"seat{seat}_claim{claim}"] = {
                "resolved_trajectory_count": len(selected),
                "same_first_root_count": len(same),
                "same_first_root_mean_responder_delta":
                    float(np.mean(differences)) if differences else None,
            }
    return {
        "games_per_seat": len(rows["blueprint"]), "target_games": target,
        "elapsed_s": elapsed,
        "seconds_per_paired_game": elapsed / max(len(rows["blueprint"]), 1),
        "projected_total_s": elapsed * target / max(len(rows["blueprint"]), 1),
        "blueprint": base, "resolved": modified,
        "resolved_minus_blueprint": delta,
        "unique_roots_solved": late_policy.total_resolves,
        "solve_wall_s": late_policy.solve_wall_s,
        "solves_by_last_claim": dict(late_policy.solve_by_last_claim),
        "solve_wall_by_last_claim": dict(late_policy.solve_wall_by_last_claim),
        "actual_late_decisions": by_claim,
        "updated_utc": utc(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--games", type=int, default=2000)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--cutoff", type=int, default=60)
    parser.add_argument("--seed", type=int, default=604070)
    parser.add_argument("--cache-roots", type=int, default=2000)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--report-every", type=int, default=10)
    args = parser.parse_args()
    if args.cutoff != 60:
        raise ValueError("This run currently fixes the late cutoff at claim ID 60")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    policy_hash = hashlib.sha256()
    for name in ("metadata.json", "blobs.npz"):
        policy_hash.update((args.policy / name).read_bytes())
    blueprint, _ = load_policy(str(args.policy))
    blueprint.device = torch.device(args.device)
    for model in (blueprint.model_p1, blueprint.model_p2):
        model.to(blueprint.device)
    blueprint.eval()
    base_br = BatchedLimitedBestResponse(blueprint, depth=1, cache_size=20_000,
                                         max_batch_histories=128)
    late = OnlineLatePolicy(base_br, args.cutoff, args.iterations, args.cache_roots)
    resolved_br = OnlineBatchedResponse(blueprint, base_br, late)
    manifest = {"base_policy": str(args.policy), "base_policy_sha256": policy_hash.hexdigest(),
                "games": args.games, "iterations": args.iterations, "cutoff": args.cutoff,
                "seed": args.seed, "cache_roots": args.cache_roots,
                "scoring": "depth1_call_posterior_scoring_v1", "device": args.device,
                "created_utc": utc()}
    atomic_json(args.output / "manifest.json", manifest)
    rng = np.random.default_rng(args.seed)
    hand_probabilities = base_br.hand_weights / base_br.hand_weights.sum()
    hands = rng.choice(base_br.n, size=(args.games, 2), p=hand_probabilities)
    uniforms = rng.random((args.games, 2, base_br.k + 1))
    rows = {"blueprint": [], "resolved": []}
    roots = {"blueprint": [[], []], "resolved": [[], []]}
    started = time.perf_counter()
    try:
        for i in range(args.games):
            for arm, solver in (("blueprint", base_br), ("resolved", resolved_br)):
                values = []
                for seat in (0, 1):
                    score, root = score_game_with_root(solver, int(hands[i, seat]), seat,
                                                       uniforms[i, seat])
                    values.append(score)
                    roots[arm][seat].append(root)
                rows[arm].append(values)
                append_jsonl(args.output / "games.jsonl", {
                    "game": i, "arm": arm, "first": values[0], "second": values[1],
                    "first_root_seat0": roots[arm][0][-1],
                    "first_root_seat1": roots[arm][1][-1],
                })
            if (i + 1) % args.report_every == 0 or i == 0 or i + 1 == args.games:
                status = summarize(rows, roots["blueprint"], roots["resolved"],
                                   late, started, args.games)
                status["status"] = "running" if i + 1 < args.games else "complete"
                atomic_json(args.output / "status.json", status)
                print(json.dumps({"event": "progress", "games_per_seat": i + 1,
                                  "elapsed_s": round(status["elapsed_s"], 1),
                                  "seconds_per_game": round(status["seconds_per_paired_game"], 2),
                                  "base_score": status["blueprint"]["exploitability_estimate"],
                                  "resolved_score": status["resolved"]["exploitability_estimate"],
                                  "delta": status["resolved_minus_blueprint"]["mean"],
                                  "solves": late.total_resolves}), flush=True)
    except Exception as exc:
        atomic_json(args.output / "status.json", {"status": "failed", "error": str(exc),
                                                   "games_per_seat": len(rows["blueprint"]),
                                                   "updated_utc": utc()})
        raise


if __name__ == "__main__":
    main()
