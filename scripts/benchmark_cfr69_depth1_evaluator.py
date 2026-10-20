from __future__ import annotations

import argparse
import cProfile
from concurrent.futures import ProcessPoolExecutor
import io
import json
import multiprocessing
from pathlib import Path
import pstats
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.serialization import load_policy
from scripts.evaluate_cfr_plus_69_depth1_call_queue import game_inputs
from scripts.run_cfr_plus_69_depth1_value_pilot import move, score_game

SOLVER = None
PROBABILITIES = None


def initialize_worker(policy_path: str) -> None:
    global SOLVER, PROBABILITIES
    torch.set_num_threads(1)
    policy, _ = load_policy(Path(policy_path))
    move(policy, "cuda")
    SOLVER = BatchedLimitedBestResponse(policy, depth=1, cache_size=20_000,
                                        max_batch_histories=128)
    PROBABILITIES = SOLVER.hand_weights / SOLVER.hand_weights.sum()


def score_range(game_indices: list[int]) -> list[tuple[int, list[float]]]:
    result = []
    for game in game_indices:
        hands, uniforms = game_inputs(417, game, PROBABILITIES, SOLVER.k)
        scores = [score_game(SOLVER, None, "call", int(hands[seat]), seat,
                             uniforms[seat], prefetch_before_choice=False)
                  for seat in (0, 1)]
        result.append((game, scores))
    return result


def run_parallel(policy_path: Path, games: int, workers: int) -> dict:
    started = time.perf_counter()
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context,
                             initializer=initialize_worker,
                             initargs=(str(policy_path),)) as pool:
        loaded = time.perf_counter()
        tasks = [list(range(offset, min(offset + 100, games)))
                 for offset in range(0, games, 100)]
        results = [row for chunk in pool.map(score_range, tasks) for row in chunk]
        warmed = time.perf_counter()
        list(pool.map(score_range, [list(range(games + offset, games + min(offset + 100, games)))
                                    for offset in range(0, games, 100)]))
        scored = time.perf_counter()
    return {"workers": workers, "games": games,
            "startup_and_scoring_s": scored - started,
            "first_batch_s": warmed - loaded,
            "warm_batch_s": scored - warmed,
            "scores": [value for _, value in sorted(results)]}


def run(policy_path: Path, games: int, prefetch_before_choice: bool) -> dict:
    torch.set_num_threads(2)
    policy, _ = load_policy(policy_path)
    move(policy, "cuda")
    solver = BatchedLimitedBestResponse(policy, depth=1, cache_size=20_000,
                                        max_batch_histories=128)
    probabilities = solver.hand_weights / solver.hand_weights.sum()
    started = time.perf_counter()
    scores = []
    for game in range(games):
        hands, uniforms = game_inputs(417, game, probabilities, solver.k)
        scores.append([score_game(solver, None, "call", int(hands[seat]), seat,
                                  uniforms[seat], prefetch_before_choice=prefetch_before_choice)
                       for seat in (0, 1)])
    return {"mode": "explicit_prefetch" if prefetch_before_choice else "choice_prefetch_only",
            "games": games, "elapsed_s": time.perf_counter() - started,
            "network_queries": solver.network_queries, "network_rows": solver.network_rows,
            "scores": scores}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--games", type=int, default=300)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    if args.profile:
        profiler = cProfile.Profile()
        profiler.enable()
        result = run(args.policy, args.games, False)
        profiler.disable()
        output = io.StringIO()
        pstats.Stats(profiler, stream=output).sort_stats("cumulative").print_stats(35)
        print(json.dumps({"games": args.games, "elapsed_s": result["elapsed_s"]}))
        print(output.getvalue())
        return
    if args.workers:
        parallel = run_parallel(args.policy, args.games, args.workers)
        reference = run(args.policy, args.games, False)
        differences = [abs(a - b) for previous, candidate in zip(reference["scores"], parallel["scores"])
                       for a, b in zip(previous, candidate)]
        print(json.dumps({**{key: value for key, value in parallel.items() if key != "scores"},
                          "reference_seconds": reference["elapsed_s"],
                          "max_score_difference": max(differences)}))
        if max(differences) > 1e-6:
            raise AssertionError("Parallel scoring changed the scores")
        return
    old = run(args.policy, args.games, True)
    new = run(args.policy, args.games, False)
    differences = [abs(a - b) for previous, candidate in zip(old["scores"], new["scores"])
                   for a, b in zip(previous, candidate)]
    print(json.dumps({"games": args.games, "max_score_difference": max(differences),
                      "old_seconds": old["elapsed_s"], "new_seconds": new["elapsed_s"],
                      "old_queries": old["network_queries"], "new_queries": new["network_queries"]}))
    if max(differences) > 1e-6:
        raise AssertionError("Prefetch modes changed the scores")


if __name__ == "__main__":
    main()
