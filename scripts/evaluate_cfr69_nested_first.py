"""Paired whole-game checks and a fresh depth-one check of a nested P1 snapshot."""
from __future__ import annotations

import argparse
from itertools import combinations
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
from scripts import run_cfr69_guarded_first_response as runner
from scripts.run_cfr69_nested_table_first import write_json


def load_snapshot(path: Path, n: int, k: int):
    opening = np.load(path / "opening.npy").astype(np.float32)
    response = np.load(path / "response.npy", mmap_mode="r")
    if opening.shape != (n, k) or response.shape != (k * (k-1) // 2, n, k+1):
        raise ValueError("Nested snapshot shape does not match game")
    rows = {(1 << c) | (1 << r): np.asarray(response[i], dtype=np.float32)
            for i, (c, r) in enumerate(combinations(range(k), 2))}
    return opening, rows


def sample_opening(probs: np.ndarray, hands: np.ndarray, draw: np.ndarray) -> np.ndarray:
    return (np.cumsum(probs[hands], axis=1) <= draw[:, None]).sum(axis=1).clip(
        0, probs.shape[1] - 1).astype(np.uint8)


def fixed_score(blueprint: Path, j_policy: Path, opening: np.ndarray,
                response_rows: dict, output: Path, games: int, batch: int,
                seed: int) -> dict:
    base, spec = load_policy(str(blueprint))
    engines = {
        "B": BatchedOpeningRollout(str(blueprint), "cuda"),
        "J": BatchedOpeningRollout(str(blueprint), "cuda", opponent=str(j_policy)),
    }
    pairs, pair_weights = deal_distribution(spec, engines["B"].hands)
    baseline_opening = runner.OverlayResponder(base, None, {})._probs(0)[:, 1:]
    rng = np.random.default_rng(seed)
    result = {}
    started = time.perf_counter()
    for name, engine in engines.items():
        sum_base = sum_new = sum_delta = sum_delta2 = 0.0
        for at in range(0, games, batch):
            count = min(batch, games-at)
            sampled = pairs[rng.choice(len(pairs), size=count, p=pair_weights)]
            h0, h1 = sampled[:, 0].astype(np.uint8), sampled[:, 1].astype(np.uint8)
            draw = rng.random(count)
            uniform = rng.random((count, engine.n_claims), dtype=np.float32)
            a0 = sample_opening(baseline_opening, h0, draw)
            a1 = sample_opening(opening, h0, draw)
            old = engine.run(h0, h1, a0, uniform)
            new = engine.run(h0, h1, a1, uniform, p1_response_rows=response_rows)
            diff = (new-old)/2
            sum_base += float(old.sum()); sum_new += float(new.sum())
            sum_delta += float(diff.sum()); sum_delta2 += float(np.square(diff).sum())
            progress = {"stage": "evaluation", "status": "running", "title": "Fixed policies",
                        "message": f"{name}: {at+count:,}/{games:,} paired games",
                        "elapsed_seconds": time.perf_counter()-started}
            write_json(output / "progress.json", progress)
        gain = sum_delta/games
        se = np.sqrt(max(sum_delta2/games-gain*gain, 0)/games)
        result[name] = {"baseline_p1_win": (1+sum_base/games)/2,
                        "nested_p1_win": (1+sum_new/games)/2,
                        "paired_gain": gain,
                        "paired_gain_ci95": [gain-1.96*se, gain+1.96*se],
                        "games": games}
        write_json(output / "metrics.json", {"fixed": result})
    truth = engines["B"].truth.cpu().numpy()
    # P2 always calls at its first decision. This is exact over the deal law.
    full_weights = np.zeros((len(engines["B"].hands), len(engines["B"].hands)))
    full_weights[pairs[:, 0], pairs[:, 1]] = pair_weights
    exact = np.einsum("ij,ic,cij->", full_weights, opening,
                      2*truth.astype(np.float64)-1, optimize=True)
    result["always_call"] = {"nested_p1_win": (1+float(exact))/2,
                              "method": "exact chance and opening sum"}
    write_json(output / "metrics.json", {"fixed": result})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--j-policy", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--games", type=int, default=262144)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20261021)
    parser.add_argument("--d1-replicates", type=int, default=8)
    parser.add_argument("--d1-games", type=int, default=8192)
    parser.add_argument("--skip-d1", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    base, spec = load_policy(str(args.blueprint))
    base.device = torch.device("cuda")
    base.model_p1.to(base.device)
    base.model_p2.to(base.device)
    base.eval()
    n, k = len(runner.OverlayResponder(base, None, {}).hands), len(base.rules.claims)
    opening, rows = load_snapshot(args.snapshot, n, k)
    result = {"snapshot": str(args.snapshot), "fixed": fixed_score(
        args.blueprint, args.j_policy, opening, rows, args.output,
        args.games, args.batch, args.seed)}
    if args.skip_d1:
        write_json(args.output / "metrics.json", result)
        write_json(args.output / "progress.json", {"stage": "evaluation",
                   "status": "complete", "title": "Fixed-policy smoke complete",
                   "message": "Fresh depth-one responder skipped for smoke"})
        print(json.dumps(result), flush=True)
        return
    write_json(args.output / "progress.json", {"stage": "evaluation", "status": "running",
               "title": "Fresh depth-one responder", "message": "Computing responder and whole-game score"})
    runner.RUN = args.output
    runner.B_PATH = args.blueprint
    runner.EVAL_REPS = args.d1_replicates
    runner.EVAL_GAMES = args.d1_games
    score, _ = runner.fresh_responder_score(None, spec, opening, rows, base)
    result["fresh_d1"] = {"p1_win": 1-score["p2_win_probability"],
                          "p1_win_ci95": [1-score["p2_win_ci95"][1],
                                          1-score["p2_win_ci95"][0]],
                          "details": score}
    write_json(args.output / "metrics.json", result)
    write_json(args.output / "progress.json", {"stage": "evaluation", "status": "complete",
               "title": "Evaluation complete", "message": "Fixed and fresh depth-one scores saved"})
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
