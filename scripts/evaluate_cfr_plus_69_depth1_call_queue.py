from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
import gc
from functools import lru_cache
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.serialization import load_policy
from liars_poker.eval.sampled_best_response import score_trajectory
from scripts.evaluate_cfr_plus_69_match_queue import candidates
from scripts.run_cfr_plus_69_depth1_value_pilot import estimate, move, score_game
from scripts.run_cfr_plus_18_neural_o4_cpu import append_jsonl, atomic_json, utc

WORKER_SOLVERS = OrderedDict()


def initialize_scoring_worker():
    torch.set_num_threads(1)


def score_games_worker(policy_path: str, device: str, seed: int, games: list[int]):
    solver = WORKER_SOLVERS.get(policy_path)
    if solver is None:
        policy, _ = load_policy(policy_path)
        move(policy, device)
        solver = BatchedLimitedBestResponse(policy, depth=1, cache_size=20_000,
                                            max_batch_histories=128)
        WORKER_SOLVERS[policy_path] = solver
        if len(WORKER_SOLVERS) > 2:
            WORKER_SOLVERS.popitem(last=False)
            gc.collect()
    else:
        WORKER_SOLVERS.move_to_end(policy_path)
    probabilities = (tuple(weights / weights.sum() for weights in solver.hand_weights_by_player)
                     if solver.spec.asymmetric_hands else solver.hand_weights / solver.hand_weights.sum())
    started = time.perf_counter()
    result = []
    for game in games:
        hands, uniforms = game_inputs(seed, game, probabilities, solver.k)
        scores = [score_trajectory(solver, int(hands[seat]), seat, uniforms[seat], prefetch=False)
                  for seat in (0, 1)]
        if not np.isfinite(scores).all():
            raise FloatingPointError("Non-finite CALL-leaf score")
        result.append({"game": game, "first": scores[0], "second": scores[1], "seed": seed})
    return result, time.perf_counter() - started


@lru_cache(maxsize=256)
def policy_fingerprint(directory: str) -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(directory).rglob("*")):
        if path.is_file():
            digest.update(str(path.relative_to(directory)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def read_games(path: Path) -> dict:
    rows = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
                if np.isfinite([row["first"], row["second"]]).all():
                    rows[int(row["game"])] = row
            except (ValueError, KeyError, TypeError):
                continue
    return rows


def jobs(root: Path, arms: tuple[str, ...] = ()) -> list:
    found = candidates(root)
    for opponent, label in (("J", "0240m"), ("S", "0420m")):
        policy = root / "opponents" / opponent
        if (policy / "metadata.json").exists():
            found.append({"arm": opponent, "snapshot": label, "policy": str(policy), "metadata": {}})
    if arms:
        found = [item for item in found if item["arm"] in arms]
    for item in found:
        item["directory"] = str(root / "depth1_call" / item["arm"] / item["snapshot"])
        path = Path(item["directory"]) / "summary.json"
        item["completed"] = json.loads(path.read_text())["games_per_seat"] if path.exists() else 0
    return found


def recency_weights(items: list) -> dict:
    weights = {}
    arms = {item["arm"] for item in items}
    for arm in arms:
        snapshots = sorted((item["snapshot"] for item in items
                            if item["arm"] == arm and item["snapshot"].endswith("i")),
                           key=lambda snapshot: int(snapshot[:-1]), reverse=True)
        for age, snapshot in enumerate(snapshots):
            weights[arm, snapshot] = (4, 3, 2)[age] if age < 3 else 1
    return weights


def continuous_priority(item: dict, weights: dict) -> tuple:
    return (item["completed"] / weights.get((item["arm"], item["snapshot"]), 1),
            not item["snapshot"].endswith("i"),
            -int(item["snapshot"][:-1]), item["arm"])


def choose_job(items: list, targets=(2000, 10000), continuous=False):
    for target in targets:
        eligible = [item for item in items if item["completed"] < target]
        if eligible:
            return min(eligible, key=lambda item: (
                not item["snapshot"].endswith("i"),
                item["arm"] in ("J", "S", "prefix"),
                -int(item["snapshot"][:-1]), item["arm"])), target
    if continuous and items:
        weights = recency_weights(items)
        item = min(items, key=lambda item: continuous_priority(item, weights))
        return item, item["completed"] + 1000
    return None, None


def queue_preview(items: list, targets=(2000, 10000), continuous=False, limit=40):
    """Return jobs in the same stage/order that choose_job will consume them."""
    waiting = []
    for stage, target in enumerate(targets):
        eligible = [item for item in items if item["completed"] < target]
        eligible.sort(key=lambda item: (
            not item["snapshot"].endswith("i"),
            item["arm"] in ("J", "S", "prefix"),
            -int(item["snapshot"][:-1]), item["arm"]))
        waiting.extend({"arm": item["arm"], "snapshot": item["snapshot"],
                        "completed": item["completed"], "target": target,
                        "stage": stage + 1} for item in eligible)
    if continuous and items:
        weights = recency_weights(items)
        continuous_items = [item for item in items if item["completed"] >= targets[-1]]
        continuous_items.sort(key=lambda item: continuous_priority(item, weights))
        waiting.extend({"arm": item["arm"], "snapshot": item["snapshot"],
                        "completed": item["completed"], "target": item["completed"] + 1000,
                        "stage": "continuous",
                        "recency_weight": weights.get((item["arm"], item["snapshot"]), 1)}
                       for item in continuous_items)
    return {"count": len(waiting), "items": waiting[:limit]}


def choose_continuation_job(items, initial, final, continuous, block_games,
                            continuation_key, continuation_target):
    item, target = choose_job(items, (initial, final), continuous)
    if not continuous or block_games <= 1000 or item is None:
        return item, target, None, 0
    staged, _ = choose_job(items, (initial, final))
    if staged is not None:
        return item, target, None, 0
    continuing = next((candidate for candidate in items
                       if (candidate["arm"], candidate["snapshot"]) == continuation_key
                       and candidate["completed"] < continuation_target), None)
    if continuing is not None:
        return continuing, continuation_target, continuation_key, continuation_target
    key = (item["arm"], item["snapshot"])
    target = item["completed"] + block_games
    return item, target, key, target


def game_inputs(seed: int, game: int, probabilities, claim_count: int):
    random = np.random.default_rng(np.random.SeedSequence([seed, game]))
    hands = ([random.choice(len(weights), p=weights) for weights in probabilities]
             if isinstance(probabilities, tuple) else random.choice(len(probabilities), size=2, p=probabilities))
    return hands, random.random((2, claim_count + 1))


def save_summary(item, rows, scoring_s, source):
    result = estimate([[row["first"], row["second"]] for _, row in sorted(rows.items())])
    if result is None:
        return
    result.update({"arm": item["arm"], "snapshot": item["snapshot"],
                   "iteration": item["metadata"].get("iteration"),
                   "training_min": item["metadata"].get("measured_training_min"),
                   "policy_sha256": policy_fingerprint(item["policy"]),
                   "method": "depth1_call_posterior_scoring_v1", "source": source,
                   "scoring_s": scoring_s, "updated_utc": utc()})
    atomic_json(Path(item["directory"]) / "summary.json", result)


def import_j_pilot(root: Path):
    pilot = root.parent / "cfr69_depth1_value_pilot"
    if not (pilot / "manifest.json").exists():
        return
    manifest = json.loads((pilot / "manifest.json").read_text())
    source_policy = Path(manifest["target"])
    item = next((item for item in jobs(root) if item["arm"] == "J"), None)
    if item is None or not source_policy.exists():
        return
    if policy_fingerprint(str(source_policy)) != policy_fingerprint(item["policy"]):
        raise ValueError("June pilot policy differs from evaluator reference; cannot reuse it")
    directory = Path(item["directory"])
    if (directory / "games.jsonl").exists():
        return
    rows = {}
    for line in (pilot / "games.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["arm"] == "call":
            rows[row["game"]] = {"game": row["game"], "first": row["first"],
                                  "second": row["second"], "source": "frozen_continuation_pilot"}
    directory.mkdir(parents=True, exist_ok=True)
    for row in rows.values():
        append_jsonl(directory / "games.jsonl", row)
    prior = json.loads((pilot / "summary.json").read_text())
    save_summary(item, rows, prior["timing_s"]["call"], "reused_J_pilot_then_independent_extensions")


def run(args):
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Evaluator CUDA is unavailable")
    torch.set_num_threads(2)
    output = args.root / "depth1_call"
    output.mkdir(parents=True, exist_ok=True)
    settings_path = output / "settings.json"
    settings = {"seed": args.seed, "method": "depth1_call_posterior_scoring_v1"}
    if settings_path.exists() and json.loads(settings_path.read_text()) != settings:
        raise ValueError("Evaluation seed or method changed; use a separate output root")
    atomic_json(settings_path, settings)
    status_path = output / "status.json"
    stopped = [False]
    signal.signal(signal.SIGTERM, lambda *_: stopped.__setitem__(0, True))
    signal.signal(signal.SIGINT, lambda *_: stopped.__setitem__(0, True))
    if not args.arm or "J" in args.arm:
        import_j_pilot(args.root)
    rows_cache = {}
    next_game_by_key = {}
    pool = (ProcessPoolExecutor(max_workers=args.workers,
                                mp_context=multiprocessing.get_context("spawn"),
                                initializer=initialize_scoring_worker)
            if args.workers > 1 else None)
    try:
        run_queue(args, output, status_path, stopped, rows_cache, next_game_by_key, pool)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    atomic_json(status_path, {"status": "paused", "focus_arms": args.arm,
                              "updated_utc": utc()})


def run_queue(args, output, status_path, stopped, rows_cache, next_game_by_key, pool):
    cached_solvers = OrderedDict()
    continuation_key = None
    continuation_target = 0
    batches = 0
    while not stopped[0] and not (args.root / "PAUSE_CALL_EVALUATOR").exists():
        available = jobs(args.root, tuple(args.arm))
        queue = queue_preview(available, (args.initial_games, args.final_games), args.continuous)
        item, target, continuation_key, continuation_target = choose_continuation_job(
            available, args.initial_games, args.final_games, args.continuous,
            args.continuous_block_games, continuation_key, continuation_target)
        if item is None:
            atomic_json(status_path, {"status": "waiting", "focus_arms": args.arm,
                                      "queue": queue, "updated_utc": utc()})
            if args.once:
                break
            time.sleep(10)
            continue
        atomic_json(status_path, {"status": "loading", "focus_arms": args.arm, "arm": item["arm"],
                                  "snapshot": item["snapshot"], "games_per_seat": item["completed"],
                                  "stage_target": target, "queue": queue, "updated_utc": utc()})
        key = (item["arm"], item["snapshot"])
        if pool is None:
            solver = cached_solvers.get(key)
            if solver is None:
                policy, _ = load_policy(item["policy"])
                move(policy, args.device)
                solver = BatchedLimitedBestResponse(policy, depth=1, cache_size=20_000,
                                                    max_batch_histories=128)
                cached_solvers[key] = solver
                if len(cached_solvers) > args.solver_cache_size:
                    cached_solvers.popitem(last=False)
                    gc.collect()
            else:
                cached_solvers.move_to_end(key)
        directory = Path(item["directory"])
        directory.mkdir(parents=True, exist_ok=True)
        game_path = directory / "games.jsonl"
        if key not in rows_cache:
            rows_cache[key] = read_games(game_path)
            next_game_by_key[key] = 0
        rows = rows_cache[key]
        summary_path = directory / "summary.json"
        previous = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        if previous and previous["policy_sha256"] != policy_fingerprint(item["policy"]):
            raise ValueError(f"Policy changed underneath saved evaluation: {key}")
        scoring_s = previous.get("scoring_s", 0.0)
        if game_path.exists() and game_path.stat().st_size:
            with game_path.open("rb+") as saved:
                saved.seek(-1, 2)
                if saved.read(1) != b"\n":
                    saved.seek(0, 2)
                    saved.write(b"\n")
        probabilities = solver.hand_weights / solver.hand_weights.sum() if pool is None else None
        started = time.perf_counter()
        game = next_game_by_key[key]
        pending = []
        while len(pending) < args.batch_games and len(rows) + len(pending) < target and not stopped[0]:
            while game in rows:
                game += 1
            pending.append(game)
            game += 1
        next_game_by_key[key] = game
        if not pending:
            break
        if pool is None:
            scored = []
            for game in pending:
                hands, uniforms = game_inputs(args.seed, game, probabilities, solver.k)
                before = time.perf_counter()
                scores = [score_game(solver, None, "call", int(hands[seat]), seat,
                                     uniforms[seat], prefetch_before_choice=False)
                          for seat in (0, 1)]
                scoring_s += time.perf_counter() - before
                if not np.isfinite(scores).all():
                    raise FloatingPointError("Non-finite CALL-leaf score")
                scored.append({"game": game, "first": scores[0], "second": scores[1],
                               "seed": args.seed})
        else:
            chunks = [pending[index::args.workers] for index in range(args.workers)]
            chunks = [chunk for chunk in chunks if chunk]
            results = list(pool.map(score_games_worker,
                                    [item["policy"]] * len(chunks),
                                    [args.device] * len(chunks),
                                    [args.seed] * len(chunks), chunks))
            scoring_s += max(elapsed for _, elapsed in results)
            scored = sorted((row for chunk, _ in results for row in chunk),
                            key=lambda row: row["game"])
        with game_path.open("a", encoding="utf-8") as saved:
            for row in scored:
                saved.write(json.dumps(row) + "\n")
                rows[row["game"]] = row
            saved.flush()
            os.fsync(saved.fileno())
        save_summary(item, rows, scoring_s, previous.get("source", "game_index_seeded"))
        queue = queue_preview(jobs(args.root, tuple(args.arm)),
                              (args.initial_games, args.final_games), args.continuous)
        atomic_json(status_path, {"status": "evaluating", "arm": item["arm"],
            "snapshot": item["snapshot"], "games_per_seat": len(rows),
            "focus_arms": args.arm, "stage_target": target, "queue": queue,
            "updated_utc": utc()})
        print(json.dumps({"arm": item["arm"], "snapshot": item["snapshot"],
                          "games_per_seat": len(rows), "batch_s": time.perf_counter() - started}), flush=True)
        batches += 1
        if args.once or (args.max_batches and batches >= args.max_batches):
            break


def main():
    parser = argparse.ArgumentParser(description="Resumable depth-one CALL-leaf snapshot queue")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=417)
    parser.add_argument("--initial-games", type=int, default=2000)
    parser.add_argument("--final-games", type=int, default=10000)
    parser.add_argument("--batch-games", type=int, default=200)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--solver-cache-size", type=int, default=1)
    parser.add_argument("--continuous-block-games", type=int, default=1000)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--continuous", action="store_true")
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--arm", action="append", default=[],
                        help="Only evaluate these arm names; may be repeated")
    args = parser.parse_args()
    if min(args.initial_games, args.final_games, args.batch_games, args.workers,
           args.solver_cache_size, args.continuous_block_games) <= 0 or args.final_games < args.initial_games:
        parser.error("Invalid evaluation counts")
    try:
        run(args)
    except Exception as error:
        output = args.root / "depth1_call"
        output.mkdir(parents=True, exist_ok=True)
        atomic_json(output / "status.json", {"status": "failed", "error": str(error), "updated_utc": utc()})
        raise


if __name__ == "__main__":
    main()
