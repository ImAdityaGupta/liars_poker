"""P1 depth-two opening search followed by receding depth-one play against Q.

The opening search sees P2's first reply, then P1's best depth-one response.
Its horizon assumes P1 calls any subsequent P2 raise, matching the existing
LimitedBestResponse(depth=2) definition. Complete-game evaluation uses D1 at
all later P1 decisions, including after P2's first reply.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts.benchmark_cfr69_opening_rollouts import deal_distribution
from scripts.build_cfr69_p2_p1_d1_column import (
    FirstReplyBPolicy, GPUFeatureFirstReplyBR, OwnedProbCache,
)
from scripts.evaluate_cfr69_p2_fresh_p1_d1 import CustomBatchedBR
from scripts.run_cfr69_nested_table_first import write_json


def root_choices(policy: FirstReplyBPolicy, output: Path,
                 pilot_pairs: int = 0) -> tuple[np.ndarray | None, dict]:
    br = GPUFeatureFirstReplyBR(policy, depth=1, cache_size=8000,
                                max_batch_histories=512)
    br._probs = OwnedProbCache(br._probs.compute, br._probs.maxsize)
    hands = np.arange(policy.n, dtype=np.int64)
    # Cross-check the native all-hand scorer against the independent matrix
    # formulation before using its scores for the opening maximization.
    for c, r in ((0, 1), (4, 8), (20, 30)):
        hid = (1 << c) | (1 << r)
        br._fetch([hid | (1 << a) for a in range(r + 1, policy.k)])
        native_actions, native = br._native_values(hid, hands, 0)
        matrix_actions, matrix = br._matmul_values(hid, hands, 0, np.float64)
        if native_actions != matrix_actions:
            raise AssertionError(f"Action mismatch at ({c}, {r})")
        np.testing.assert_allclose(native, matrix, rtol=1e-7, atol=1e-7)
    root = np.zeros((policy.n, policy.k), dtype=np.float64)
    triples = [[(1 << c) | (1 << r) | (1 << a)
                for r in range(c+1, policy.k) for a in range(r+1, policy.k)]
               for c in range(policy.k)]
    began = time.perf_counter()
    completed_pairs = 0
    for c in range(policy.k):
        br._fetch([1 << c])
        br._fetch(triples[c])
        probability = policy.first[c, :, 0]
        sign = np.where(br.truth[c], 1.0, -1.0)
        root[:, c] = (br.blockers * probability[None, :] * sign).sum(axis=1)
        for r in range(c+1, policy.k):
            hid = (1 << c) | (1 << r)
            actions, values = br._native_values(hid, hands, 0)
            root[:, c] += values.max(axis=1)
            completed_pairs += 1
            if pilot_pairs and completed_pairs >= pilot_pairs:
                result = {"status": "pilot", "public_pairs": completed_pairs,
                          "three_claim_policy_histories": sum(len(x) for x in triples[:c+1]),
                          "seconds": time.perf_counter()-began,
                          "network_rows": br.network_rows}
                write_json(output / "opening_search_pilot.json", result)
                return None, result
        if (c+1) % 4 == 0 or c == policy.k-1:
            write_json(output / "opening_search_progress.json", {
                "completed_opening_claims": c+1, "total_opening_claims": policy.k,
                "public_pairs": completed_pairs,
                "seconds": time.perf_counter()-began,
                "network_rows": br.network_rows})
            print(json.dumps({"completed_opening_claims": c+1,
                              "public_pairs": completed_pairs,
                              "seconds": time.perf_counter()-began}), flush=True)
    opening = root.argmax(axis=1).astype(np.uint8)
    np.save(output / "opening_d2.npy", opening)
    result = {"status": "complete", "public_pairs": completed_pairs,
              "three_claim_policy_histories": sum(map(len, triples)),
              "seconds": time.perf_counter()-began,
              "network_rows": br.network_rows}
    write_json(output / "opening_search_metrics.json", result)
    return opening, result


def summarize(p1_d1: np.ndarray, p1_d2: np.ndarray, seconds: float) -> dict:
    def estimate(values: np.ndarray) -> tuple[float, list[float]]:
        transformed = (1.0-values.astype(np.float64))/2.0
        mean = float(transformed.mean())
        half = float(1.96*transformed.std(ddof=1)/np.sqrt(len(transformed)))
        return mean, [mean-half, mean+half]
    d1, d1_ci = estimate(p1_d1)
    d2, d2_ci = estimate(p1_d2)
    paired = (p1_d1.astype(np.float64)-p1_d2.astype(np.float64))/2.0
    delta = float(paired.mean())
    half = float(1.96*paired.std(ddof=1)/np.sqrt(len(paired)))
    return {"games": len(paired), "p2_win_vs_d1": d1,
            "p2_win_vs_d1_ci95": d1_ci,
            "p2_win_vs_root_d2_then_d1": d2,
            "p2_win_vs_root_d2_then_d1_ci95": d2_ci,
            "paired_p2_win_change": delta,
            "paired_p2_win_change_ci95": [delta-half, delta+half],
            "whole_game_eval_seconds": seconds}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--pilot-pairs", type=int, default=0)
    ap.add_argument("--games", type=int, default=65536)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=20261124)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    policy = FirstReplyBPolicy(args.blueprint, args.snapshot,
                               prefetch_histories=128)
    d2_open, search = root_choices(policy, args.output, args.pilot_pairs)
    if d2_open is None:
        print(json.dumps(search), flush=True)
        return
    d1 = CustomBatchedBR(policy, depth=1, cache_size=8000)
    hands = np.arange(policy.n)
    d1_open = d1.depth_one_choices_many(
        [0]*policy.n, hands, 0, history_batch_size=32).astype(np.uint8)
    if np.any(d1_open >= policy.k):
        raise AssertionError("Invalid depth-one opening claim")
    np.save(args.output / "opening_d1.npy", d1_open)
    policy.engine.responder = d1
    policy.engine.batch_responder = True
    policy.engine.responder_history_batch_size = 32
    table = torch.as_tensor(np.load(args.snapshot / "p2_first.npy"), device="cuda")
    pairs, weights = deal_distribution(policy.spec, d1.hands)
    rng = np.random.default_rng(args.seed)
    d1_values, d2_values = [], []
    started = time.perf_counter()
    for at in range(0, args.games, args.batch):
        count = min(args.batch, args.games-at)
        deals = pairs[rng.choice(len(pairs), size=count, p=weights)]
        h0 = deals[:, 0].astype(np.uint8)
        h1 = deals[:, 1].astype(np.uint8)
        draw = rng.random((count, policy.k), dtype=np.float32)
        d1_values.append(policy.engine.run(
            h0, h1, d1_open[h0], draw, responder_seat=0,
            p2_first_table=table))
        d2_values.append(policy.engine.run(
            h0, h1, d2_open[h0], draw, responder_seat=0,
            p2_first_table=table))
        if (at+count) % 16384 == 0:
            print(json.dumps({"evaluated_games": at+count,
                              "seconds": time.perf_counter()-started}), flush=True)
    result = summarize(np.concatenate(d1_values), np.concatenate(d2_values),
                       time.perf_counter()-started)
    result["opening_search"] = search
    result["changed_opening_hand_types"] = int(np.count_nonzero(d1_open != d2_open))
    result["seed"] = args.seed
    write_json(args.output / "metrics.json", result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
