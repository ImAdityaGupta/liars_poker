"""Discover P1 third-decision public roots from M08 whole-game play.

This is a bounded, batched smoke/coverage collector for a frozen early policy.
It counts each sampled continuing path by its surviving Call probability mass.
"""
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
from scripts.benchmark_cfr69_opening_rollouts import (
    BatchedOpeningRollout, deal_distribution,
)
from scripts.cfr69_sparse_third import (
    DenseFirstResponseOverlay, SparseThirdDecisionOverlay, empty_overlay,
)
from scripts.evaluate_cfr69_nested_first import load_snapshot, sample_opening
from scripts.run_cfr69_guarded_first_response import OverlayResponder
from scripts.cfr69_nested_handoff import P1PrefixPolicy
from scripts.run_cfr69_online_response_meta import full_d1_reference_engine


def run(args: argparse.Namespace) -> dict:
    torch.set_num_threads(1)
    started = time.perf_counter()
    device = torch.device(args.device)
    base, spec = load_policy(str(args.blueprint))
    base.device = device
    base.model_p1.to(device)
    base.model_p2.to(device)
    base.eval()
    claim_count = len(base.rules.claims)
    engine = BatchedOpeningRollout(str(args.blueprint), args.device)
    hand_count = len(engine.hands)
    opening, responder_rows = load_snapshot(args.snapshot, hand_count, claim_count)
    first = DenseFirstResponseOverlay(np.load(args.snapshot / "response.npy"),
                                      claim_count=claim_count,
                                      hand_count=hand_count, device=device)
    third = (SparseThirdDecisionOverlay.load(args.sparse_snapshot,
                                            claim_count=claim_count,
                                            hand_count=hand_count, device=device)
             if args.sparse_snapshot else
             empty_overlay(claim_count, hand_count, device))
    responder_rows.update(third.as_responder_rows())
    covered = {tuple(int(c) for c in root) for root in third.roots}
    r7_source = (P1PrefixPolicy.from_files(args.r7_snapshot / "opening.npy",
                                           args.r7_snapshot)
                 if args.r7_snapshot else None)
    pairs, weights = deal_distribution(spec, engine.hands)
    results = {}
    for option in args.opponents:
        games = args.r7_games if option == "R7" and args.r7_games else args.games
        if option == "B":
            run_engine = engine
        elif option == "J":
            run_engine = BatchedOpeningRollout(str(args.blueprint), args.device,
                                               opponent=str(args.j_policy))
        elif option == "D1":
            run_engine = BatchedOpeningRollout(str(args.blueprint), args.device)
            run_engine.responder = OverlayResponder(
                base, opening, responder_rows, cache_size=args.responder_cache)
            run_engine.batch_responder = True
            run_engine.responder_history_batch_size = args.history_batch_size
        elif option == "R7":
            if r7_source is None:
                raise ValueError("R7 discovery requires --r7-snapshot")
            run_engine = full_d1_reference_engine(
                args.blueprint, args.device, r7_source, None,
                args.history_batch_size)
        else:
            raise ValueError(f"Unknown opponent {option}")
        rng = np.random.default_rng(args.seed + {"B": 0, "J": 1, "D1": 2,
                                                     "R7": 3}[option])
        root_mass: dict[tuple[int, ...], float] = {}
        total_payoff = 0.0
        run_started = time.perf_counter()
        for start in range(0, games, args.batch):
            stop = min(start + args.batch, games)
            count = stop - start
            selected = pairs[rng.choice(len(pairs), size=count, p=weights)]
            h0 = selected[:, 0].astype(np.uint8)
            h1 = selected[:, 1].astype(np.uint8)
            c = sample_opening(opening, h0, rng.random(count))
            draw = rng.random((count, claim_count), dtype=np.float32)
            payoff = run_engine.run(h0, h1, c, draw,
                                    p1_first_overlay=first,
                                    p1_third_overlay=third,
                                    third_root_mass=root_mass)
            total_payoff += float(payoff.sum())
        duration = time.perf_counter() - run_started
        ordered = sorted(root_mass.items(), key=lambda pair: pair[1], reverse=True)
        results[option] = {
            "games": games,
            "p1_win": (1 + total_payoff / games) / 2,
            "seconds": duration,
            "unique_roots": len(ordered),
            "third_decision_reach_mass": sum(root_mass.values()) / games,
            "covered_third_reach_mass": (
                sum(mass for root, mass in root_mass.items() if root in covered)
                / games),
            "roots": [{"history": list(root), "mass": mass / games}
                      for root, mass in ordered],
            "responder_network_rows": (run_engine.responder.network_rows
                                       if run_engine.responder is not None else 0),
        }
        print(json.dumps({"opponent": option, "seconds": round(duration, 2),
                          "unique_roots": len(ordered),
                          "third_decision_reach_mass":
                          round(results[option]["third_decision_reach_mass"], 6),
                          "p1_win": round(results[option]["p1_win"], 6)}), flush=True)
    output = {"snapshot": str(args.snapshot), "blueprint": str(args.blueprint),
              "sparse_snapshot": str(args.sparse_snapshot)
              if args.sparse_snapshot else None,
              "seed": args.seed, "device": args.device,
              "r7_source_snapshot": str(args.r7_snapshot)
              if args.r7_snapshot else None,
              "elapsed_seconds": time.perf_counter() - started,
              "results": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--j-policy", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--sparse-snapshot", type=Path)
    parser.add_argument("--r7-snapshot", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--opponents", nargs="+", choices=("B", "J", "D1", "R7"),
                        default=("B", "J", "D1"))
    parser.add_argument("--games", type=int, default=8192)
    parser.add_argument("--r7-games", type=int)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--responder-cache", type=int, default=100_000)
    parser.add_argument("--history-batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261022)
    args = parser.parse_args()
    if args.games < 1 or args.batch < 1 or (args.r7_games is not None
                                            and args.r7_games < 1):
        parser.error("Games and batch must be positive")
    run(args)


if __name__ == "__main__":
    main()
