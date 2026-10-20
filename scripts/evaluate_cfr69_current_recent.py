#!/usr/bin/env python3
"""Compare historical O4 with current and commit-once recent policies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.serialization import load_policy
from scripts.evaluate_cfr_plus_69_depth1_call_queue import game_inputs, policy_fingerprint
from scripts.run_cfr_plus_69_depth1_value_pilot import move, score_game
from scripts.run_cfr69_average_weight_study import interval
from scripts.run_cfr_plus_18_neural_o4_cpu import atomic_json, append_jsonl, utc


class RecentMixtureBestResponse(BatchedLimitedBestResponse):
    def __init__(self, policies, weights):
        if not policies or len(policies) != len(weights):
            raise ValueError("Provide a positive weight for each recent policy")
        self.components = [BatchedLimitedBestResponse(policy, depth=1, cache_size=20_000,
                                                      max_batch_histories=128)
                           for policy in policies]
        self.component_weights = np.asarray(weights, dtype=np.float64)
        if np.any(self.component_weights < 0) or self.component_weights.sum() <= 0:
            raise ValueError("Mixture weights must be nonnegative and sum positively")
        self.component_weights /= self.component_weights.sum()
        super().__init__(policies[0], depth=1, cache_size=20_000, max_batch_histories=128)

    def _probs_uncached(self, hid: int) -> np.ndarray:
        self._fetch([hid])
        return self._probs.rows[hid]

    def _fetch(self, hids: list[int]) -> None:
        pending = [hid for hid in dict.fromkeys(hids) if hid not in self._probs]
        if not pending:
            return
        for component in self.components:
            component._fetch(pending)
        for hid in pending:
            actor = hid.bit_count() & 1
            likelihoods = np.stack([
                weight * component._reach(hid, 1 - actor)
                for weight, component in zip(self.component_weights, self.components)
            ])
            total = likelihoods.sum(axis=0)
            probabilities = np.stack([component._probs(hid) for component in self.components])
            numerator = np.einsum("ch,cha->ha", likelihoods, probabilities)
            fallback = np.einsum("c,cha->ha", self.component_weights, probabilities)
            mixed = np.where(total[:, None] > 0, numerator / np.maximum(total[:, None], 1e-300),
                             fallback)
            self._probs.put(hid, mixed.astype(np.float32))


def load_solver(paths: list[Path], device: str):
    policies = []
    for path in paths:
        policy, _ = load_policy(str(path))
        move(policy, device)
        policies.append(policy)
    if len(policies) == 1:
        return BatchedLimitedBestResponse(policies[0], depth=1, cache_size=20_000,
                                          max_batch_histories=128)
    return RecentMixtureBestResponse(policies, np.ones(len(policies)))


def read_rows(path: Path) -> dict[int, list[float]]:
    rows = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = json.loads(line)
                rows[int(row["game"])] = [float(row["first"]), float(row["second"])]
            except (ValueError, KeyError, TypeError):
                continue
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--current", type=Path, required=True)
    parser.add_argument("--recent", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--historical-games", type=Path,
                        help="Existing indexed games for the identical historical policy and seed")
    parser.add_argument("--games", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=47017)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.games < 2:
        parser.error("At least two games are required for intervals")
    torch.set_num_threads(2)
    candidates = {"historical": [args.historical], "current": [args.current],
                  "recent": args.recent}
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {"policies": {name: [str(path.resolve()) for path in paths]
                             for name, paths in candidates.items()},
                "fingerprints": {name: [policy_fingerprint(str(path)) for path in paths]
                                 for name, paths in candidates.items()},
                "seed": args.seed, "method": "depth1_call_commit_once_recent_v1",
                "historical_games": (str(args.historical_games.resolve())
                                     if args.historical_games else None)}
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("Existing evaluation manifest differs")
    atomic_json(manifest_path, manifest)
    results = {}
    if args.historical_games:
        existing_summary = json.loads((args.historical_games.parent / "summary.json").read_text())
        if existing_summary["policy_sha256"] != manifest["fingerprints"]["historical"][0]:
            raise ValueError("Historical game scores belong to a different policy")
        settings = json.loads((args.historical_games.parent.parent.parent / "settings.json").read_text())
        if settings["seed"] != args.seed:
            raise ValueError("Historical game scores use a different random seed")
        historical_rows = read_rows(args.historical_games)
        if not all(game in historical_rows for game in range(args.games)):
            raise ValueError("Historical game scores do not cover the requested indexed games")
    else:
        historical_rows = None
    for name, paths in candidates.items():
        saved = args.output / f"{name}.jsonl"
        rows = historical_rows if name == "historical" and historical_rows is not None else read_rows(saved)
        solver = None if rows is historical_rows else load_solver(paths, args.device)
        hand_probs = None if solver is None else solver.hand_weights / solver.hand_weights.sum()
        started = time.perf_counter()
        for game in range(args.games):
            if game in rows:
                continue
            hands, uniforms = game_inputs(args.seed, game, hand_probs, solver.k)
            scores = [score_game(solver, None, "call", int(hands[seat]), seat,
                                 uniforms[seat], prefetch_before_choice=False)
                      for seat in (0, 1)]
            if not np.isfinite(scores).all():
                raise FloatingPointError(f"Nonfinite score for {name} game {game}")
            rows[game] = scores
            append_jsonl(saved, {"game": game, "first": scores[0], "second": scores[1]})
            if (game + 1) % 1000 == 0:
                print(f"{name}: {game + 1}/{args.games} games", flush=True)
        values = np.asarray([rows[game] for game in range(args.games)])
        results[name] = {"score": interval(values), "seconds": time.perf_counter() - started,
                         "seat_means": values.mean(axis=0).tolist()}
        if name != "historical":
            control = (historical_rows if historical_rows is not None
                       else read_rows(args.output / "historical.jsonl"))
            matched = np.asarray([values[game] - control[game] for game in range(args.games)])
            results[name]["paired_delta_from_historical"] = interval(matched, subtract_one=False)
        atomic_json(args.output / "summary.json", {"updated_utc": utc(), "results": results})
        print(name, json.dumps(results[name]), flush=True)
    current_rows = read_rows(args.output / "current.jsonl")
    recent_rows = read_rows(args.output / "recent.jsonl")
    paired = np.asarray([np.asarray(recent_rows[game]) - np.asarray(current_rows[game])
                         for game in range(args.games)])
    atomic_json(args.output / "summary.json", {
        "updated_utc": utc(), "results": results,
        "recent_minus_current": interval(paired, subtract_one=False),
    })


if __name__ == "__main__":
    main()
