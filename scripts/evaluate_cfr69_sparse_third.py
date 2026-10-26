"""Paired M08-versus-sparse-suffix evaluation, with fresh P2 D1 checks."""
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
from scripts.cfr69_sparse_third import DenseFirstResponseOverlay, SparseThirdDecisionOverlay
from scripts.evaluate_cfr69_nested_first import load_snapshot, sample_opening
from scripts import run_cfr69_guarded_first_response as runner


def paired_fixed(args, opening, first, third, spec, hands) -> dict:
    pairs, weights = deal_distribution(spec, hands)
    result = {}
    for name in ("B", "J"):
        engine = BatchedOpeningRollout(str(args.blueprint), args.device,
                                       opponent=str(args.j_policy) if name == "J" else None)
        rng = np.random.default_rng(args.seed + (0 if name == "B" else 1))
        sum_old = sum_new = sum_old_sq = sum_new_sq = sum_diff = sum_sq = 0.0
        started = time.perf_counter()
        for start in range(0, args.games, args.batch):
            count = min(args.batch, args.games-start)
            sampled = pairs[rng.choice(len(pairs), size=count, p=weights)]
            h0, h1 = sampled[:, 0].astype(np.uint8), sampled[:, 1].astype(np.uint8)
            c = sample_opening(opening, h0, rng.random(count))
            draw = rng.random((count, engine.n_claims), dtype=np.float32)
            old = engine.run(h0, h1, c, draw, p1_first_overlay=first)
            new = engine.run(h0, h1, c, draw, p1_first_overlay=first,
                             p1_third_overlay=third)
            delta = (new-old) / 2
            sum_old += float(old.sum())
            sum_new += float(new.sum())
            sum_old_sq += float(np.square(old).sum())
            sum_new_sq += float(np.square(new).sum())
            sum_diff += float(delta.sum())
            sum_sq += float(np.square(delta).sum())
        gain = sum_diff / args.games
        se = np.sqrt(max(sum_sq / args.games - gain*gain, 0) / args.games)
        old_win = (1+sum_old/args.games)/2
        new_win = (1+sum_new/args.games)/2
        old_se = np.sqrt(max(sum_old_sq / args.games - (sum_old / args.games)**2,
                             0) / args.games) / 2
        new_se = np.sqrt(max(sum_new_sq / args.games - (sum_new / args.games)**2,
                             0) / args.games) / 2
        result[name] = {"m08_p1_win": (1+sum_old/args.games)/2,
                        "sparse_p1_win": (1+sum_new/args.games)/2,
                        "m08_p1_win_ci95": [old_win-1.96*old_se,
                                             old_win+1.96*old_se],
                        "sparse_p1_win_ci95": [new_win-1.96*new_se,
                                                new_win+1.96*new_se],
                        "paired_gain": gain,
                        "paired_gain_ci95": [gain-1.96*se, gain+1.96*se],
                        "games": args.games,
                        "seconds": time.perf_counter()-started}
        print(json.dumps({"opponent": name, **result[name]}), flush=True)
    return result


def run(args) -> dict:
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    base, spec = load_policy(str(args.blueprint))
    base.device = torch.device(args.device)
    base.model_p1.to(base.device)
    base.model_p2.to(base.device)
    base.eval()
    probe = BatchedOpeningRollout(str(args.blueprint), args.device)
    n, k = len(probe.hands), probe.n_claims
    opening, first_rows = load_snapshot(args.snapshot, n, k)
    first = DenseFirstResponseOverlay(np.load(args.snapshot / "response.npy"),
                                      claim_count=k, hand_count=n,
                                      device=args.device)
    third = SparseThirdDecisionOverlay.load(args.sparse_snapshot,
                                             claim_count=k, hand_count=n,
                                             device=args.device)
    result = {"early_snapshot": str(args.snapshot),
              "sparse_snapshot": str(args.sparse_snapshot),
              "third_roots": len(third.roots),
              "fixed": paired_fixed(args, opening, first, third, spec, probe.hands)}
    if not args.skip_d1:
        if args.device != "cuda":
            raise ValueError("Current fresh-D1 evaluation uses the CUDA rollout runner")
        runner.RUN = args.output
        runner.B_PATH = args.blueprint
        runner.EVAL_REPS = args.d1_replicates
        runner.EVAL_GAMES = args.d1_games
        control, _ = runner.fresh_responder_score(
            None, spec, opening, first_rows, base)
        result["m08_fresh_d1"] = {"p1_win": 1-control["p2_win_probability"],
                                  "details": control}
        candidate, _ = runner.fresh_responder_score(
            None, spec, opening, first_rows, base,
            p1_third_overlay=third)
        result["sparse_fresh_d1"] = {
            "p1_win": 1-candidate["p2_win_probability"],
            "details": candidate}
        paired = (np.asarray(candidate["replicate_p1_payoffs"], dtype=np.float64)
                  - np.asarray(control["replicate_p1_payoffs"],
                               dtype=np.float64)) / 2
        gain = float(paired.mean())
        se = (float(paired.std(ddof=1) / np.sqrt(len(paired)))
              if len(paired) > 1 else float("nan"))
        result["fresh_d1_paired_change"] = {
            "p1_win_change": gain,
            "p1_win_change_ci95": [gain-1.96*se, gain+1.96*se],
            "replicate_changes": paired.tolist(),
            "conditional_on_constructed_responders": True}
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2),
                                               encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--j-policy", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--sparse-snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--games", type=int, default=8192)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--d1-replicates", type=int, default=4)
    parser.add_argument("--d1-games", type=int, default=2048)
    parser.add_argument("--skip-d1", action="store_true")
    parser.add_argument("--seed", type=int, default=20261022)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if min(args.games, args.batch, args.d1_replicates, args.d1_games) < 1:
        parser.error("Games, batch, and replicate counts must be positive")
    print(json.dumps(run(args), indent=2), flush=True)


if __name__ == "__main__":
    main()
