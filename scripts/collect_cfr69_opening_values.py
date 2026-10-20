"""Collect complete-game returns after forced opening claims for fixed continuations.

Each candidate hand is crossed with every opening claim. The opponent hand is
sampled from the exact conditional deal distribution once per replicate and
shared across claims/options. CALL is integrated exactly at every continuation
decision; only continuing claims are sampled. Arrays are checkpointed by hand.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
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

OPTION_NAMES = ("snapshot", "call_x4", "raise_x4")


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def policy_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for name in ("metadata.json", "blobs.npz"):
        digest.update((path / name).read_bytes())
    return digest.hexdigest()


def atomic_json(path: Path, data: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temp.replace(path)


def rollout(solver, h0: int, h1: int, opening: int, option: int,
            uniforms: np.ndarray) -> float:
    """Unbiased banked-CALL estimate of P0's signed return from one opening."""
    history = 1 << opening
    mass = 1.0
    result = 0.0
    hands = (h0, h1)
    for depth in range(solver.k):
        actor = history.bit_count() & 1
        claim = history.bit_length() - 1
        row = solver._probs(history)[hands[actor]]
        if claim == solver.k - 1:
            call_p = 1.0
        elif option == 1 and actor == 1:
            call_p = 4.0 * float(row[0]) / (4.0 * float(row[0]) + 1.0 - float(row[0]))
        elif option == 2 and actor == 1:
            call_p = float(row[0]) / (float(row[0]) + 4.0 * (1.0 - float(row[0])))
        else:
            call_p = float(row[0])
        truth = bool(solver.truth[claim][h0, h1])
        p0_return = (1.0 if truth else -1.0) if actor == 1 else (-1.0 if truth else 1.0)
        result += mass * call_p * p0_return
        mass *= 1.0 - call_p
        if mass < 1e-12 or claim == solver.k - 1:
            break
        next_claims = np.arange(claim + 1, solver.k, dtype=np.int64)
        weights = np.asarray(row[next_claims + 1], dtype=np.float64)
        total = float(weights.sum())
        if total <= 0:
            raise ValueError(f"No continuing mass at {history}")
        idx = min(int(np.searchsorted(np.cumsum(weights), uniforms[depth] * total,
                                      side="right")), len(next_claims) - 1)
        history |= 1 << int(next_claims[idx])
    if not (-1.000001 <= result <= 1.000001):
        raise ValueError(f"Rollout return outside [-1, 1]: {result}")
    return result


def run(args) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    policy, spec = load_policy(str(args.base))
    policy.device = torch.device(args.device)
    for model in (policy.model_p1, policy.model_p2):
        model.to(policy.device)
    policy.eval()
    solver = BatchedLimitedBestResponse(policy, depth=1, cache_size=25000,
                                        max_batch_histories=128)
    if solver.k != 69:
        raise ValueError("Expected a 69-claim policy")
    n = solver.n
    pairs, probability = deal_distribution(spec, solver.hands)
    pair_weights = np.zeros((n, n), dtype=np.float64)
    pair_weights[pairs[:, 0], pairs[:, 1]] = probability
    values_path = args.output / "values.npy"
    opponents_path = args.output / "opponent_hands.npy"
    status_path = args.output / "status.json"
    if status_path.exists():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if (status["policy_sha256"] != policy_hash(args.base) or
                status["replicates"] != args.replicates or
                status["seed"] != args.seed):
            raise ValueError("Existing output manifest does not match this run")
        values = np.lib.format.open_memmap(values_path, mode="r+")
        opponents = np.lib.format.open_memmap(opponents_path, mode="r+")
    else:
        values = np.lib.format.open_memmap(values_path, mode="w+", dtype=np.float32,
                                           shape=(n, args.replicates, solver.k, 3))
        opponents = np.lib.format.open_memmap(opponents_path, mode="w+", dtype=np.uint8,
                                              shape=(n, args.replicates))
        status = {"policy": str(args.base), "policy_sha256": policy_hash(args.base),
                  "seed": args.seed, "replicates": args.replicates,
                  "hand_count": n, "claims": solver.k,
                  "options": list(OPTION_NAMES), "completed_hands": 0,
                  "device": args.device, "created_utc": utc()}
        atomic_json(status_path, status)
    start = time.perf_counter()
    for h0 in range(status["completed_hands"], min(n, args.max_hands or n)):
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, h0]))
        cond = pair_weights[h0] / pair_weights[h0].sum()
        for rep in range(args.replicates):
            h1 = int(rng.choice(n, p=cond))
            opponents[h0, rep] = h1
            for opening in range(solver.k):
                uniforms = rng.random(solver.k)
                for option in range(3):
                    values[h0, rep, opening, option] = rollout(
                        solver, h0, h1, opening, option, uniforms)
        values.flush()
        opponents.flush()
        status["completed_hands"] = h0 + 1
        status["elapsed_s_this_invocation"] = time.perf_counter() - start
        status["updated_utc"] = utc()
        status["network_rows"] = solver.network_rows
        atomic_json(status_path, status)
        print(json.dumps({"hand": h0 + 1, "of": n,
                          "elapsed_s": round(status["elapsed_s_this_invocation"], 1),
                          "projected_s": round(status["elapsed_s_this_invocation"] *
                                               (n - h0 - 1) / max(1, h0 + 1 -
                                               int(status.get("starting_hand", 0))), 1)}), flush=True)
    if status["completed_hands"] == n:
        status["status"] = "complete"
        atomic_json(status_path, status)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=32)
    parser.add_argument("--seed", type=int, default=604079)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--max-hands", type=int, default=0)
    args = parser.parse_args()
    if args.replicates < 2 or args.max_hands < 0:
        parser.error("replicates must be >=2 and max-hands >=0")
    run(args)


if __name__ == "__main__":
    main()
