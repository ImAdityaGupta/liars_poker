"""Bounded evaluator correctness and throughput sweep on the Showdown VM."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from liars_poker.core import GameSpec
from liars_poker.policies.neural import NeuralPolicy
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.eval.sampled_best_response import sample_scores, score_trajectory
from liars_poker.eval.gpu_sampled_best_response import TensorD1Evaluator, counter_uniforms
from liars_poker.serialization import load_policy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=4096)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--hands", type=int, nargs=2, default=[2, 2])
    parser.add_argument("--reference-games", type=int, default=64)
    parser.add_argument("--batches", type=int, nargs="+", default=[256, 1024, 4096, 8192])
    parser.add_argument("--rows", type=int, nargs="+", default=[4096, 16384, 65536])
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(51)
    spec = GameSpec(6, 4, args.hands[0], ("RankHigh", "Pair", "TwoPair", "Trips", "FullHouse", "Quads"), True,
                    hand_size_p2=args.hands[1])
    policy = NeuralPolicy(spec, hidden_sizes=(1024, 1024), device="cuda")
    # Nontrivial strategy: both hidden layers and logits actually matter.
    with torch.no_grad():
        for model in (policy.model_p1, policy.model_p2):
            model.net[-1].weight.normal_(0, .1)
            model.net[-1].bias.normal_(0, .5)
            model.eval()
    if args.policy:
        policy, _ = load_policy(args.policy)
        policy.device = torch.device("cuda")
        policy.model_p1.cuda().eval()
        policy.model_p2.cuda().eval()
    solver = BatchedLimitedBestResponse(policy)
    gpu = TensorD1Evaluator(policy)
    error = 0
    for seat in (0, 1):
        draws = counter_uniforms(73, 0, args.reference_games, 71, seat)
        weights = solver.hand_weights_by_player[seat]
        hands = np.searchsorted(np.cumsum(weights / weights.sum()), draws[:, 0])
        observed = gpu.play_draws(hands, draws[:, 1:], seat)
        expected = np.array([score_trajectory(solver, int(h), seat, u) for h, u in zip(hands, draws[:, 1:])])
        error = max(error, float(np.max(np.abs(observed - expected))))
        np.testing.assert_allclose(observed, expected, atol=2e-6)
    print(json.dumps({"correctness_max_score_error": error}), flush=True)
    records = []
    started = time.perf_counter()
    sample_scores(solver, games=args.reference_games, seed=99)
    baseline_s = time.perf_counter() - started
    baseline = {"method": "generic_reference", "games_each_seat": args.reference_games, "seconds": baseline_s,
                "games_both_seats_per_s": 2 * args.reference_games / baseline_s}
    print(json.dumps(baseline), flush=True)
    for rows in args.rows:
        for batch in args.batches:
            gpu = TensorD1Evaluator(policy, inference_rows=rows)
            gpu.sample_scores(games=32)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            begin = time.perf_counter()
            values = gpu.sample_scores(games=args.games, seed=81, trajectory_batch_size=batch)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - begin
            record = {"trajectory_batch": batch, "inference_rows": rows,
                      "games_each_seat": args.games, "seconds": seconds,
                      "games_both_seats_per_s": 2 * args.games / seconds,
                      "mean_br_wins": values.mean(0).tolist(), "network_rows": gpu.network_rows,
                      "peak_GiB": torch.cuda.max_memory_allocated() / 2**30}
            records.append(record)
            print(json.dumps(record), flush=True)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps({"correctness_max_score_error": error,
                                              "baseline": baseline, "sweep": records}, indent=2))


if __name__ == "__main__":
    main()
