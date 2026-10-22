"""Score pure B as P1 against its own D1 responder, fixed J, and fixed B."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.serialization import load_policy
from scripts import run_cfr69_guarded_first_response as runner
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution


def main() -> None:
    out = Path("artifacts/cfr69_pure_b_baseline_20261021")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    policy, spec = load_policy(str(runner.B_PATH))
    policy.device = torch.device("cuda")
    policy.model_p1.to(policy.device)
    policy.model_p2.to(policy.device)
    policy.eval()
    br = BatchedLimitedBestResponse(policy, depth=1)
    hands = tuple(br.hands)
    opening = np.asarray(br._probs(0)[:, 1:], dtype=np.float32)
    opening /= np.maximum(opening.sum(axis=1, keepdims=True), 1e-30)

    runner.RUN = out
    runner.EVAL_REPS = 64
    runner.EVAL_GAMES = 16384
    d1, responder = runner.fresh_responder_score(None, spec, opening, {}, policy)
    (out / "score_depth1.json").write_text(json.dumps(d1, indent=2), encoding="utf-8")
    del responder, br
    torch.cuda.empty_cache()

    pairs, pair_probability = deal_distribution(spec, hands)
    results = {}
    for opponent_name, opponent_path in (("J", str(runner.J_PATH)), ("B", None)):
        engine = BatchedOpeningRollout(str(runner.B_PATH), "cuda", opponent=opponent_path)
        replicate_payoffs = []
        for rep in range(16):
            rng = np.random.default_rng(np.random.SeedSequence([20261020, 991, rep]))
            selected_pairs = rng.choice(len(pairs), size=8192, p=pair_probability)
            sampled = pairs[selected_pairs]
            h0 = sampled[:, 0].astype(np.uint8)
            h1 = sampled[:, 1].astype(np.uint8)
            opening_draw = rng.random(8192)
            selected_opening = (np.cumsum(opening[h0], axis=1) <=
                                opening_draw[:, None]).sum(axis=1).astype(np.uint8)
            uniforms = rng.random((8192, len(policy.rules.claims)), dtype=np.float32)
            returns = np.empty(8192, dtype=np.float32)
            for lo in range(0, 8192, 2048):
                hi = min(lo + 2048, 8192)
                returns[lo:hi] = engine.run(
                    h0[lo:hi], h1[lo:hi], selected_opening[lo:hi],
                    uniforms[lo:hi], p1_response_rows={})
            replicate_payoffs.append(float(returns.mean()))
        mean_payoff = float(np.mean(replicate_payoffs))
        se = float(np.std(replicate_payoffs, ddof=1) /
                   np.sqrt(len(replicate_payoffs)) / 2.0)
        results[opponent_name] = {
            "replicates": 16,
            "games_per_replicate": 8192,
            "p1_win_probability": (1.0 + mean_payoff) / 2.0,
            "p1_win_ci95": [
                (1.0 + mean_payoff) / 2.0 - 1.96 * se,
                (1.0 + mean_payoff) / 2.0 + 1.96 * se,
            ],
            "replicate_p1_payoffs": replicate_payoffs,
        }
        (out / f"score_{opponent_name}.json").write_text(
            json.dumps(results[opponent_name], indent=2), encoding="utf-8")
        del engine
        torch.cuda.empty_cache()
    summary = {
        "policy": "pure B as P1, using B at opening and throughout",
        "depth1_p1_win_probability": d1["p2_win_probability"] * 0.0 +
                                     (1.0 - d1["p2_win_probability"]),
        "depth1_p1_win_ci95": [1.0 - d1["p2_win_ci95"][1],
                               1.0 - d1["p2_win_ci95"][0]],
        "fixed_opponents": results,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
