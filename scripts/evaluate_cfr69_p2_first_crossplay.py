"""Matched-deal crossplay for a tabular P2 first reply followed by B."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.serialization import load_policy
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution
from scripts.evaluate_cfr69_nested_first import load_snapshot
from scripts.evaluate_cfr69_nested_p2 import p1_response_probs, sample
from scripts.run_cfr69_nested_table_first import fallback_policy_rows, write_json
from scripts.run_cfr69_start_depth3_pilot import rollout_three_claim_prefix


def one_batch(engine: BatchedOpeningRollout, opening: np.ndarray,
              response: np.ndarray | None, response_index: np.ndarray,
              first: np.ndarray, h0: np.ndarray, h1: np.ndarray,
              uniforms: np.ndarray) -> np.ndarray:
    truth = engine.truth.cpu().numpy()
    result = np.empty(len(h0), np.float32)
    c = sample(opening[h0], uniforms[:, 0]).astype(np.int64)
    p2_action = sample(first[c, h1], uniforms[:, 1])
    p2_called = p2_action == 0
    result[p2_called] = np.where(truth[c[p2_called], h0[p2_called],
                                       h1[p2_called]], 1, -1)
    active = np.flatnonzero(~p2_called)
    if not len(active):
        return result
    r = p2_action[active] - 1
    if np.any(r <= c[active]):
        raise AssertionError("Illegal P2 first reply")
    if response is None:
        p1_probs = p1_response_probs(engine, h0[active], c[active], r)
    else:
        p1_probs = response[response_index[c[active], r], h0[active]]
    p1_action = sample(p1_probs, uniforms[active, 2])
    p1_called = p1_action == 0
    called_ids = active[p1_called]
    result[called_ids] = np.where(truth[r[p1_called], h0[called_ids],
                                        h1[called_ids]], -1, 1)
    alive = active[~p1_called]
    if not len(alive):
        return result
    a = p1_action[~p1_called] - 1
    cc = c[alive]
    rr = r[~p1_called]
    if np.any(a <= rr):
        raise AssertionError("Illegal P1 response")
    claims = np.column_stack((cc, rr, a)).astype(np.uint8)
    result[alive] = rollout_three_claim_prefix(
        engine, h0[alive], h1[alive], claims, uniforms[alive])
    return result


def summarize(values: np.ndarray) -> dict:
    win = (1 + values.mean()) / 2
    se = values.std(ddof=1) / (2 * np.sqrt(len(values)))
    return {"p1_win": float(win), "ci95": [float(win - 1.96 * se),
                                            float(win + 1.96 * se)],
            "games": len(values)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--j-policy", type=Path, required=True)
    ap.add_argument("--m10-snapshot", type=Path, required=True)
    ap.add_argument("--p2-snapshot", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--games", type=int, default=8192)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=20261025)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = ap.parse_args()
    torch.set_num_threads(1)
    base, spec = load_policy(str(args.blueprint))
    b = BatchedOpeningRollout(str(args.blueprint), args.device)
    j_b = BatchedOpeningRollout(str(args.j_policy), args.device,
                                opponent=str(args.blueprint))
    k, n = b.n_claims, len(b.hands)
    m10_opening, _ = load_snapshot(args.m10_snapshot, n, k)
    m10_response = np.load(args.m10_snapshot / "response.npy", mmap_mode="r")
    response_index = np.full((k, k), -1, np.int32)
    for i, (c, r) in enumerate(combinations(range(k), 2)):
        response_index[c, r] = i
    opening = {"B": fallback_policy_rows(b, 0, np.empty((1, 0), np.uint8))
               [0, :, 1:].cpu().numpy(),
               "J": fallback_policy_rows(j_b, 0, np.empty((1, 0), np.uint8))
               [0, :, 1:].cpu().numpy(),
               "M10": m10_opening}
    first = {"B": fallback_policy_rows(b, 1,
                                        np.arange(k, dtype=np.uint8)[:, None])
             .cpu().numpy(),
             "Q": np.load(args.p2_snapshot / "p2_first.npy", mmap_mode="r")}
    if first["Q"].shape != first["B"].shape:
        raise ValueError("P2 first-reply table shape differs from B")
    pairs, weights = deal_distribution(spec, b.hands)
    rng = np.random.default_rng(args.seed)
    values = {(p1, p2): [] for p1 in ("B", "J", "M10") for p2 in ("B", "Q")}
    args.output.mkdir(parents=True, exist_ok=True)
    for at in range(0, args.games, args.batch):
        count = min(args.batch, args.games - at)
        pair = pairs[rng.choice(len(pairs), size=count, p=weights)]
        h0, h1 = pair[:, 0], pair[:, 1]
        uniforms = rng.random((count, k), dtype=np.float32)
        for p1 in ("B", "J", "M10"):
            engine = j_b if p1 == "J" else b
            response = m10_response if p1 == "M10" else None
            for p2 in ("B", "Q"):
                payoff = one_batch(engine, opening[p1], response,
                                   response_index, first[p2], h0, h1, uniforms)
                values[p1, p2].append(payoff)
        if at % (4 * args.batch) == 0 or at + count == args.games:
            write_json(args.output / "progress.json", {
                "stage": "crossplay", "games": at + count,
                "target_games": args.games})
    metrics = {}
    for p1 in ("B", "J", "M10"):
        baseline = np.concatenate(values[p1, "B"])
        candidate = np.concatenate(values[p1, "Q"])
        diff = (candidate - baseline) / 2
        metrics[p1] = {"B": summarize(baseline), "Q": summarize(candidate),
                       "Q_minus_B_p1_win": float(diff.mean()),
                       "Q_minus_B_ci95": [float(diff.mean() - 1.96 *
                          diff.std(ddof=1) / np.sqrt(len(diff))),
                          float(diff.mean() + 1.96 *
                          diff.std(ddof=1) / np.sqrt(len(diff)))]}
    write_json(args.output / "metrics.json", metrics)
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
