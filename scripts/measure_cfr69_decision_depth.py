"""Measure when games end by P1 decision number against each policy's own P2 D1."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.serialization import load_policy
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution
from scripts.cfr69_sparse_third import DenseFirstResponseOverlay
from scripts.evaluate_cfr69_nested_first import load_snapshot, sample_opening
from scripts.run_cfr69_guarded_first_response import OverlayResponder


def run(args: argparse.Namespace) -> dict:
    torch.set_num_threads(1)
    base, spec = load_policy(str(args.blueprint))
    device = torch.device(args.device)
    base.device = device
    base.model_p1.to(device)
    base.model_p2.to(device)
    base.eval()
    probe = OverlayResponder(base, None, {})
    hands = probe.hands
    claim_count = probe.k
    pairs, pair_weights = deal_distribution(spec, hands)
    output = {"blueprint": str(args.blueprint), "games_per_policy": args.games,
              "seed": args.seed, "batch": args.batch, "policies": {}}

    for label, snapshot in [("B", None), ("M03+B", args.m03_snapshot),
                            ("M08+B", args.m08_snapshot)]:
        started = time.perf_counter()
        if snapshot is None:
            opening = probe._probs(0)[:, 1:].astype(np.float32)
            rows = {}
            first = None
        else:
            opening, rows = load_snapshot(snapshot, len(hands), claim_count)
            first = DenseFirstResponseOverlay(
                np.load(snapshot / "response.npy"), claim_count=claim_count,
                hand_count=len(hands), device=device)
        engine = BatchedOpeningRollout(str(args.blueprint), args.device)
        engine.responder = OverlayResponder(base, opening, rows,
                                            cache_size=args.responder_cache)
        engine.batch_responder = True
        engine.responder_history_batch_size = args.history_batch_size
        rng = np.random.default_rng(args.seed)
        sums = np.zeros(1 + (claim_count + 1) // 2, dtype=np.float64)
        squares = np.zeros_like(sums)
        payoff_sum = 0.0
        for start in range(0, args.games, args.batch):
            count = min(args.batch, args.games - start)
            selected = pairs[rng.choice(len(pairs), size=count, p=pair_weights)]
            h0, h1 = selected[:, 0].astype(np.uint8), selected[:, 1].astype(np.uint8)
            c = sample_opening(opening, h0, rng.random(count))
            draw = rng.random((count, claim_count), dtype=np.float32)
            terminal = np.zeros((count, len(sums)), dtype=np.float32)
            payoff = engine.run(h0, h1, c, draw, p1_first_overlay=first,
                                terminal_decisions=terminal)
            sums += terminal.sum(axis=0, dtype=np.float64)
            squares += np.square(terminal, dtype=np.float64).sum(axis=0)
            payoff_sum += float(payoff.sum())
        means = sums / args.games
        variances = np.maximum(squares / args.games - np.square(means), 0)
        output["policies"][label] = {
            "snapshot": str(snapshot) if snapshot else None,
            "terminal_by_p1_decision": means.tolist(),
            "terminal_se": np.sqrt(variances / args.games).tolist(),
            "terminal_mass_sum": float(means.sum()),
            "reach_p1_third_or_later": float(means[3:].sum()),
            "p1_win": float((1 + payoff_sum / args.games) / 2),
            "seconds": time.perf_counter() - started,
            "responder_network_rows": engine.responder.network_rows,
        }
        print(json.dumps({"policy": label,
                          "ended_after_first": round(float(means[1]), 6),
                          "ended_after_second": round(float(means[2]), 6),
                          "reached_third": round(float(means[3:].sum()), 6),
                          "mass_sum": round(float(means.sum()), 6),
                          "seconds": round(time.perf_counter() - started, 2)}),
              flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--m03-snapshot", type=Path, required=True)
    parser.add_argument("--m08-snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--games", type=int, default=65536)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--responder-cache", type=int, default=100_000)
    parser.add_argument("--history-batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261023)
    args = parser.parse_args()
    if args.games < 1 or args.batch < 1:
        parser.error("Games and batch must be positive")
    run(args)


if __name__ == "__main__":
    main()
