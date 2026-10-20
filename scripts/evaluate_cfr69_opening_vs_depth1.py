"""Complete games against a depth-one responder rebuilt for each opening policy."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.algo.br_limited_dense import LimitedBestResponse
from liars_poker.infoset import CALL
from liars_poker.serialization import load_policy
from scripts.run_cfr69_late_resolve_pilot import deal_distribution


class OpeningOverlay:
    def __init__(self, base, opening):
        self.spec = base.spec
        self.opening = np.zeros((base.n, base.k + 1), dtype=np.float64)
        self.opening[:, 1:] = opening
        self.base = base

    def probabilities_for_hid(self, hid):
        return self.opening if hid == 0 else self.base._probs(hid)


def play(base, responder, hands, opening_row, uniforms):
    opening = min(int(np.searchsorted(np.cumsum(opening_row), uniforms[0],
                                      side="right")), base.k - 1)
    history = 1 << opening
    mass = 1.0
    payoff = 0.0
    for depth in range(1, base.k + 1):
        actor = history.bit_count() & 1
        claim = history.bit_length() - 1
        truth = bool(base.truth[claim][hands[0], hands[1]])
        if actor == 1:
            action = responder._choice(history, hands[1], 1)
            if action == CALL:
                payoff += mass * (1.0 if truth else -1.0)
                break
            history |= 1 << int(action)
            continue
        row = base._probs(history)[hands[0]]
        call_p = 1.0 if claim == base.k - 1 else float(row[0])
        payoff += mass * call_p * (-1.0 if truth else 1.0)
        mass *= 1.0 - call_p
        if mass < 1e-12 or claim == base.k - 1:
            break
        claims = np.arange(claim + 1, base.k, dtype=np.int64)
        probs = np.asarray(row[claims + 1], dtype=np.float64)
        total = probs.sum()
        if total <= 0:
            raise ValueError("No continuing mass")
        idx = min(int(np.searchsorted(np.cumsum(probs), uniforms[depth] * total,
                                      side="right")), len(claims) - 1)
        history |= 1 << int(claims[idx])
    return (payoff + 1.0) / 2.0


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    policy, spec = load_policy(str(args.base))
    policy.device = torch.device(args.device)
    for model in (policy.model_p1, policy.model_p2):
        model.to(policy.device)
    policy.eval()
    base = BatchedLimitedBestResponse(policy, depth=1, cache_size=25000,
                                      max_batch_histories=128)
    rows = np.load(args.policies)
    names = args.arms
    if not names or len(set(names)) != len(names) or names[0] != "B":
        raise ValueError("Arms must be unique and start with B")
    responders = [LimitedBestResponse(OpeningOverlay(base, rows[name]), depth=1)
                  for name in names]
    pairs, probability = deal_distribution(spec, base.hands)
    rng = np.random.default_rng(args.seed)
    scores = np.lib.format.open_memmap(args.output / "scores.npy", mode="w+",
                                       dtype=np.float32, shape=(args.games, len(names)))
    start = time.perf_counter()
    for game in range(args.games):
        hands = tuple(map(int, pairs[rng.choice(len(pairs), p=probability)]))
        uniforms = rng.random(base.k + 2)
        for i, name in enumerate(names):
            scores[game, i] = play(base, responders[i], hands, rows[name][hands[0]],
                                   uniforms)
        if (game + 1) % args.report_every == 0 or game + 1 == args.games:
            scores.flush()
            observed = np.asarray(scores[:game + 1], dtype=np.float64)
            delta = observed - observed[:, :1]
            se = (delta.std(axis=0, ddof=1) / np.sqrt(game + 1)
                  if game else np.zeros(len(names)))
            status = {"games": game + 1, "target_games": args.games,
                      "elapsed_s": time.perf_counter() - start,
                      "mean_win": observed.mean(axis=0).tolist(),
                      "delta_vs_B": delta.mean(axis=0).tolist(),
                      "delta_ci95": np.stack((delta.mean(axis=0) - 1.96 * se,
                                               delta.mean(axis=0) + 1.96 * se),
                                              axis=1).tolist(),
                      "arms": names, "seed": args.seed,
                      "updated_utc": datetime.now(timezone.utc).isoformat()}
            temp = args.output / "status.json.tmp"
            temp.write_text(json.dumps(status, indent=2), encoding="utf-8")
            temp.replace(args.output / "status.json")
            print(json.dumps({"games": game + 1, "elapsed_s": round(status["elapsed_s"], 1),
                              "delta_vs_B": status["delta_vs_B"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--policies", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=604082)
    parser.add_argument("--report-every", type=int, default=100)
    parser.add_argument("--arms", nargs="+", default=["B", "S", "M2000", "M_half"])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
