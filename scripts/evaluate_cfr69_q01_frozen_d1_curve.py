"""Score Q01 CFR+ snapshots against optimized early play and frozen D1(Q01)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts.benchmark_cfr69_opening_rollouts import deal_distribution
from scripts.build_cfr69_p2_p1_d1_column import FirstReplyBPolicy
from scripts.evaluate_cfr69_p2_fresh_p1_d1 import CustomBatchedBR
from scripts.run_cfr69_nested_table_first import write_json


def estimate_p2(values: np.ndarray) -> dict:
    p2 = (1.0-values.astype(np.float64))/2.0
    mean = float(p2.mean())
    half = float(1.96*p2.std(ddof=1)/np.sqrt(len(p2)))
    return {"p2_win": mean, "p2_win_ci95": [mean-half, mean+half],
            "games": len(p2)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--responder-snapshot", type=Path, required=True)
    ap.add_argument("--defender-root", type=Path, required=True)
    ap.add_argument("--early-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--games", type=int, default=65536)
    ap.add_argument("--final-games", type=int, default=524288)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=20261124)
    args = ap.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    frozen = FirstReplyBPolicy(args.blueprint, args.responder_snapshot,
                               prefetch_histories=128)
    responder = CustomBatchedBR(frozen, depth=1, cache_size=8000)
    engine = frozen.engine
    engine.responder = responder
    engine.batch_responder = True
    engine.responder_history_batch_size = 32
    original = engine._response_actions
    pairs, weights = deal_distribution(frozen.spec, responder.hands)
    restricted = json.loads((args.early_root / "restricted.json").read_text())
    summary = []
    started = time.perf_counter()
    for index, iteration in enumerate(range(200, 2001, 200)):
        tag = f"snapshot_{iteration:05d}"
        snapshot = args.defender_root / tag
        destination = args.output / tag / "metrics.json"
        if destination.exists():
            item = json.loads(destination.read_text())
            summary.append(item)
            continue
        policy = np.load(args.early_root / f"restricted_policy_{index}.npz")
        opening = policy["opening"].astype(np.uint8)
        response = torch.as_tensor(policy["response"].astype(np.int64),
                                   device="cuda")
        if opening.shape != (frozen.n,) or response.shape != (
                frozen.k, frozen.k, frozen.n):
            raise AssertionError(f"Wrong early policy shape for {tag}")
        first_table = torch.as_tensor(np.load(snapshot / "p2_first.npy"),
                                      device="cuda")

        def choose(history, last, hand, depth, seat=1):
            if seat == 0 and depth == 1:
                first = history.argmax(dim=1)
                actions = response[first, last, hand]
                if bool((actions == -2).any()):
                    raise AssertionError("Missing optimized P1 first response")
                return actions
            return original(history, last, hand, depth, seat)

        engine._response_actions = choose
        games = args.final_games if iteration == 2000 else args.games
        rng = np.random.default_rng(args.seed)
        returns = []
        point_started = time.perf_counter()
        for at in range(0, games, args.batch):
            count = min(args.batch, games-at)
            deal = pairs[rng.choice(len(pairs), size=count, p=weights)]
            h0, h1 = deal[:, 0].astype(np.uint8), deal[:, 1].astype(np.uint8)
            draws = rng.random((count, frozen.k), dtype=np.float32)
            returns.append(engine.run(h0, h1, opening[h0], draws,
                                      responder_seat=0,
                                      p2_first_table=first_table))
            if (at+count) % 16384 == 0:
                write_json(args.output / "progress.json", {
                    "status": "running", "iteration": iteration,
                    "evaluated_games": at+count, "target_games": games,
                    "completed_snapshots": len(summary),
                    "elapsed_seconds": time.perf_counter()-started})
                print(json.dumps({"iteration": iteration,
                                  "evaluated_games": at+count,
                                  "seconds": time.perf_counter()-point_started}),
                      flush=True)
            if iteration == 2000 and at+count == 65536:
                write_json(args.output / "final_65536_check.json",
                           estimate_p2(np.concatenate(returns)))
        result = estimate_p2(np.concatenate(returns))
        result.update({"iteration": iteration,
                       "responder_snapshot": str(args.responder_snapshot),
                       "defender_snapshot": str(snapshot),
                       "saved_leaf_p2_win": restricted["results"][str(snapshot)][
                           "p2_win_restricted"],
                       "seconds": time.perf_counter()-point_started,
                       "seed": args.seed})
        write_json(destination, result)
        summary.append(result)
    engine._response_actions = original
    write_json(args.output / "curve.json", {
        "attacker": "P1 opening and first response optimized against each Q01 snapshot; frozen D1(Q01) thereafter",
        "points": summary})
    write_json(args.output / "progress.json", {
        "status": "complete", "completed_snapshots": len(summary),
        "elapsed_seconds": time.perf_counter()-started})
    print(json.dumps({"completed_snapshots": len(summary),
                      "seconds": time.perf_counter()-started}), flush=True)


if __name__ == "__main__":
    main()
