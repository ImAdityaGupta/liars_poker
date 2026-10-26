"""Optimize P2's first reply to frozen M09 using the saved R9 suffix values.

R9 is the full receding depth-one P2 responder to M09. M09's opening and first
response are fixed, so the first P2 reply is a one-player backward induction
problem; CFR+ is unnecessary for this conditional attacker audit.
"""
from __future__ import annotations

import argparse
from itertools import combinations
import time
from pathlib import Path

import numpy as np
import torch

from liars_poker.serialization import load_policy
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution
from scripts.evaluate_cfr69_nested_first import load_snapshot, sample_opening
from scripts.run_cfr69_guarded_first_response import OverlayResponder
from scripts.run_cfr69_nested_table_first import write_json


def optimize_first_reply(blueprint: Path, snapshot: Path, base_table: Path,
                         r9_column: Path, output: Path):
    started = time.perf_counter()
    engine = BatchedOpeningRollout(str(blueprint), "cuda")
    base, spec = load_policy(str(blueprint))
    base.device = torch.device("cuda")
    base.model_p1.to(base.device)
    base.model_p2.to(base.device)
    base.eval()
    n, k = len(engine.hands), engine.n_claims
    opening, response_rows = load_snapshot(snapshot, n, k)
    pairs, weights = deal_distribution(spec, engine.hands)
    if not np.array_equal(pairs, np.load(base_table / "hand_pairs.npy")):
        raise AssertionError("Hand-pair order differs from R9 column")
    if not np.array_equal(np.load(r9_column.parent / "public_indices.npy"),
                          np.arange(52394)):
        raise AssertionError("R9 public-history order is incomplete")
    mm = np.load(r9_column, mmap_mode="r")
    if mm.shape != (52394, len(pairs)) or mm.dtype != np.float16:
        raise AssertionError("Unexpected R9 column shape or dtype")

    h0 = torch.as_tensor(pairs[:, 0].astype(np.int64), device="cuda")
    h1 = torch.as_tensor(pairs[:, 1].astype(np.int64), device="cuda")
    weights_t = torch.as_tensor(weights, device="cuda", dtype=torch.float64)
    opening_t = torch.as_tensor(opening, device="cuda", dtype=torch.float64)
    score = torch.full((k, n, k+1), -torch.inf, dtype=torch.float64, device="cuda")
    root = 0
    with torch.inference_mode():
        for c in range(k):
            reach = weights_t * opening_t[h0, c]
            # P2 calling the opening wins exactly when P1's claim is false.
            sign = torch.where(engine.truth[c, h0, h1], -1.0, 1.0).double()
            score[c, :, 0] = 0
            score[c, :, 0].index_add_(0, h1, reach * sign)
            for r in range(c+1, k):
                hid = (1 << c) | (1 << r)
                response = torch.as_tensor(np.array(response_rows[hid], copy=True), device="cuda",
                                           dtype=torch.float64)[h0]
                sign = torch.where(engine.truth[r, h0, h1], 1.0, -1.0).double()
                value = torch.zeros(n, dtype=torch.float64, device="cuda")
                value.index_add_(0, h1, reach * response[:, 0] * sign)
                count = k-r-1
                if count:
                    leaf = torch.as_tensor(np.asarray(mm[root:root+count],
                                                      dtype=np.float32),
                                           device="cuda", dtype=torch.float64)
                    weighted = -leaf * (reach[None] *
                                        response[:, r+2:k+1].T)
                    sums = torch.zeros((count, n), dtype=torch.float64, device="cuda")
                    sums.scatter_add_(1, h1[None].expand(count, -1), weighted)
                    value += sums.sum(dim=0)
                score[c, :, r+1] = value
                root += count
            if (c+1) % 8 == 0:
                print({"opening_claims": c+1, "public_roots": root,
                       "seconds": round(time.perf_counter()-started, 2)}, flush=True)
    if root != len(mm):
        raise AssertionError(f"Consumed {root} R9 roots, expected {len(mm)}")
    chosen_columns = score.argmax(dim=2).cpu().numpy().astype(np.int16)
    # The score table uses column 0 for CALL and column claim+1 for a raise;
    # the rollout responder expects CALL=-1 and the zero-based claim itself.
    chosen = chosen_columns - 1

    # Score the ordinary D1(M09) first-reply actions using *the same* leaves.
    # Agreement with its separate whole-game estimate checks reach/sign logic.
    responder = OverlayResponder(base, opening, response_rows, cache_size=8000)
    existing = np.full((k, n), -2, dtype=np.int16)
    hands = np.arange(n, dtype=np.int64)
    for c in range(k):
        existing[c] = responder.depth_one_choices_many(
            [1 << c] * n, hands, 1, history_batch_size=32)
    prior_cols = np.where(existing == -1, 0, existing+1)
    c_idx = torch.arange(k, device="cuda")[:, None]
    h_idx = torch.arange(n, device="cuda")[None, :]
    prior_idx = torch.as_tensor(prior_cols, dtype=torch.long, device="cuda")
    p2_old = (1.0 + float(score[c_idx, h_idx, prior_idx].sum())) / 2.0
    p2_new = (1.0 + float(score.max(dim=2).values.sum())) / 2.0
    output.mkdir(parents=True, exist_ok=True)
    np.save(output / "p2_first_d1.npy", existing)
    np.save(output / "p2_first_optimized.npy", chosen)
    info = {"snapshot": str(snapshot), "r9_column": str(r9_column),
            "old_p2_win_saved_leaf_prediction": p2_old,
            "optimized_p2_win_saved_leaf_prediction": p2_new,
            "changed_first_reply_rows": int(np.count_nonzero(existing != chosen)),
            "total_first_reply_rows": k*n,
            "optimization_seconds": time.perf_counter()-started}
    write_json(output / "restricted_metrics.json", info)
    return engine, spec, opening, response_rows, responder, existing, chosen, info


def paired_replay(engine, spec, opening, response_rows, responder,
                  chosen, games: int, batch: int, seed: int, output: Path):
    engine.responder = responder
    engine.batch_responder = True
    engine.responder_history_batch_size = 32
    original = engine._response_actions
    choice_t = torch.as_tensor(chosen, dtype=torch.long, device="cuda")

    def optimized(history, last, hand, depth, seat=1):
        if depth == 0 and seat == 1:
            result = choice_t[last, hand]
            return torch.where(result == -1, -1, result)
        return original(history, last, hand, depth, seat)

    pairs, weights = deal_distribution(spec, engine.hands)
    rng = np.random.default_rng(seed)
    old_payoff, new_payoff = [], []
    started = time.perf_counter()
    try:
        for at in range(0, games, batch):
            count = min(batch, games-at)
            deal = pairs[rng.choice(len(pairs), size=count, p=weights)]
            h0, h1 = deal[:, 0].astype(np.uint8), deal[:, 1].astype(np.uint8)
            root_draw = rng.random(count)
            first_claim = sample_opening(opening, h0, root_draw)
            draws = rng.random((count, engine.n_claims), dtype=np.float32)
            engine._response_actions = original
            old_payoff.append(engine.run(h0, h1, first_claim, draws,
                                         p1_response_rows=response_rows,
                                         responder_seat=1))
            engine._response_actions = optimized
            new_payoff.append(engine.run(h0, h1, first_claim, draws,
                                         p1_response_rows=response_rows,
                                         responder_seat=1))
            if (at+count) % 16384 == 0:
                print({"evaluated_games": at+count,
                       "seconds": round(time.perf_counter()-started, 2)}, flush=True)
    finally:
        engine._response_actions = original
    old = np.concatenate(old_payoff).astype(np.float64)
    new = np.concatenate(new_payoff).astype(np.float64)
    p2_old = (1.0-old)/2.0
    p2_new = (1.0-new)/2.0
    delta = p2_new-p2_old

    def estimate(x):
        mean = float(x.mean())
        half = float(1.96*x.std(ddof=1)/np.sqrt(len(x)))
        return mean, [mean-half, mean+half]

    old_mean, old_ci = estimate(p2_old)
    new_mean, new_ci = estimate(p2_new)
    gain, gain_ci = estimate(delta)
    result = {"games": games, "seed": seed,
              "p2_win_vs_receding_d1": old_mean,
              "p2_win_vs_receding_d1_ci95": old_ci,
              "p2_win_vs_optimized_first_then_d1": new_mean,
              "p2_win_vs_optimized_first_then_d1_ci95": new_ci,
              "paired_p2_gain": gain, "paired_p2_gain_ci95": gain_ci,
              "whole_game_seconds": time.perf_counter()-started}
    write_json(output / "whole_game_metrics.json", result)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--base-table", type=Path, required=True)
    ap.add_argument("--r9-column", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--games", type=int, default=131072)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=20261124)
    ap.add_argument("--skip-replay", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)
    setup = optimize_first_reply(args.blueprint, args.snapshot, args.base_table,
                                 args.r9_column, args.output)
    if args.skip_replay:
        print(setup[7], flush=True)
        return
    result = paired_replay(*setup[:4], setup[4], setup[6], args.games,
                           args.batch, args.seed, args.output)
    print({"restricted": setup[7], "whole_game": result}, flush=True)


if __name__ == "__main__":
    main()
