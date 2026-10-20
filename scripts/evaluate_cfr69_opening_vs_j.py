"""Paired complete-game evaluation of fixed first-seat opening-policy overlays."""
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
from liars_poker.serialization import load_policy
from scripts.run_cfr69_late_resolve_pilot import deal_distribution


def utc():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temp.replace(path)


def play(base, other, hands, opening_row, uniforms):
    opening = min(int(np.searchsorted(np.cumsum(opening_row), uniforms[0],
                                      side="right")), base.k - 1)
    history = 1 << opening
    mass = 1.0
    payoff = 0.0
    for depth in range(1, base.k + 1):
        actor = history.bit_count() & 1
        claim = history.bit_length() - 1
        solver = base if actor == 0 else other
        row = solver._probs(history)[hands[actor]]
        call_p = 1.0 if claim == base.k - 1 else float(row[0])
        truth = bool(base.truth[claim][hands[0], hands[1]])
        signed = (1.0 if truth else -1.0) if actor == 1 else (-1.0 if truth else 1.0)
        payoff += mass * call_p * signed
        mass *= 1.0 - call_p
        if mass < 1e-12 or claim == base.k - 1:
            break
        claims = np.arange(claim + 1, base.k, dtype=np.int64)
        probs = np.asarray(row[claims + 1], dtype=np.float64)
        total = probs.sum()
        if total <= 0:
            raise ValueError(f"No continuing mass at {history}")
        idx = min(int(np.searchsorted(np.cumsum(probs), uniforms[depth] * total,
                                      side="right")), len(claims) - 1)
        history |= 1 << int(claims[idx])
    return (payoff + 1.0) / 2.0, opening


def report(scores, count, names, started, games):
    data = np.asarray(scores[:count], dtype=np.float64)
    base = data[:, 0]
    arms = {}
    for col, name in enumerate(names):
        row = data[:, col]
        diff = row - base
        se = float(diff.std(ddof=1) / np.sqrt(count)) if count > 1 else None
        arms[name] = {"win_rate": float(row.mean()),
                      "delta_vs_B": float(diff.mean()),
                      "delta_ci95": ([float(diff.mean() - 1.96 * se),
                                      float(diff.mean() + 1.96 * se)]
                                     if se is not None else None)}
    return {"completed_games": count, "target_games": games,
            "elapsed_s": time.perf_counter() - started,
            "arms": arms, "updated_utc": utc(),
            "status": "complete" if count == games else "running"}


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    base_policy, spec = load_policy(str(args.base))
    opponent_policy, other_spec = load_policy(str(args.opponent))
    if spec != other_spec:
        raise ValueError("Different game specs")
    for policy in (base_policy, opponent_policy):
        policy.device = torch.device(args.device)
        for model in (policy.model_p1, policy.model_p2):
            model.to(policy.device)
        policy.eval()
    base = BatchedLimitedBestResponse(base_policy, depth=1, cache_size=25000,
                                      max_batch_histories=128)
    other = BatchedLimitedBestResponse(opponent_policy, depth=1, cache_size=25000,
                                       max_batch_histories=128)
    policies = np.load(args.policies)
    names = args.arms
    if not names or len(set(names)) != len(names) or names[0] != "B":
        raise ValueError("Arms must be unique and start with B")
    if not all(name in policies for name in names):
        raise ValueError(f"Missing an evaluation arm: {names}")
    rows = [np.asarray(policies[name], dtype=np.float64) for name in names]
    for row in rows:
        if row.shape != (base.n, base.k) or not np.allclose(row.sum(axis=1), 1.0):
            raise ValueError("Invalid opening-policy rows")
    pairs, pair_probability = deal_distribution(spec, base.hands)
    score_path = args.output / "scores.npy"
    hand_path = args.output / "hands.npy"
    opening_path = args.output / "openings.npy"
    status_path = args.output / "status.json"
    if status_path.exists():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if (status["games"] != args.games or status["seed"] != args.seed or
                status["arms"] != names):
            raise ValueError("Existing evaluation manifest does not match")
        scores = np.lib.format.open_memmap(score_path, mode="r+")
        hand_rows = np.lib.format.open_memmap(hand_path, mode="r+")
        opening_rows = np.lib.format.open_memmap(opening_path, mode="r+")
        start_game = status["completed_games"]
        rng = np.random.default_rng()
        rng.bit_generator.state = status["rng_state"]
    else:
        scores = np.lib.format.open_memmap(score_path, mode="w+", dtype=np.float32,
                                           shape=(args.games, len(names)))
        hand_rows = np.lib.format.open_memmap(hand_path, mode="w+", dtype=np.uint8,
                                              shape=(args.games, 2))
        opening_rows = np.lib.format.open_memmap(opening_path, mode="w+", dtype=np.uint8,
                                                 shape=(args.games, len(names)))
        rng = np.random.default_rng(args.seed)
        start_game = 0
        status = {"seed": args.seed, "games": args.games, "arms": names,
                  "candidate_seat": 0, "opponent": str(args.opponent),
                  "policies": str(args.policies), "completed_games": 0,
                  "rng_state": rng.bit_generator.state, "created_utc": utc()}
        atomic_json(status_path, status)
    started = time.perf_counter()
    for game in range(start_game, args.games):
        h0, h1 = map(int, pairs[rng.choice(len(pairs), p=pair_probability)])
        hand_rows[game] = (h0, h1)
        uniforms = rng.random(base.k + 2)
        openings = []
        for col, row in enumerate(rows):
            scores[game, col], opening = play(base, other, (h0, h1), row[h0], uniforms)
            openings.append(opening)
            opening_rows[game, col] = opening
        if (game + 1) % args.report_every == 0 or game + 1 == args.games:
            scores.flush()
            hand_rows.flush()
            opening_rows.flush()
            status["completed_games"] = game + 1
            status["rng_state"] = rng.bit_generator.state
            status["opening_changed_vs_B"] = {
                name: int(np.sum(opening_rows[:game + 1, 0] !=
                                 opening_rows[:game + 1, col]))
                for col, name in enumerate(names) if col > 0
            }
            status["result"] = report(scores, game + 1, names, started, args.games)
            atomic_json(status_path, status)
            print(json.dumps({"completed": game + 1,
                              "elapsed_s": round(status["result"]["elapsed_s"], 1),
                              "arms": {name: status["result"]["arms"][name]["delta_vs_B"]
                                       for name in names}}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--opponent", type=Path, required=True)
    parser.add_argument("--policies", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--games", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=604081)
    parser.add_argument("--report-every", type=int, default=5000)
    parser.add_argument("--arms", nargs="+", default=["B", "S", "M2000", "M_half"])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
