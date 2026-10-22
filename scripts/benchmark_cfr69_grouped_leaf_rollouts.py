"""Check and time shared-first-decision three-claim suffix rollouts.

Each benchmark batch has one public three-claim history and all compatible
ordered hand pairs. The P2 policy's first row depends only on P2's hand and
that history, so one row per P2 hand is reused across P1 hands and replicates.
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
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution
from scripts.run_cfr69_start_depth3_pilot import rollout_three_claim_prefix


@torch.inference_mode()
def grouped_first_rollout(engine: BatchedOpeningRollout, h0: np.ndarray,
                          h1: np.ndarray, triple: tuple[int, int, int],
                          uniforms: np.ndarray) -> np.ndarray:
    """Same per-row draws/payoffs as the baseline; share only P2's first row."""
    device = engine.device
    n = len(h0)
    first, second, last_claim = triple
    h0_t = torch.as_tensor(h0.astype(np.int64), device=device)
    h1_t = torch.as_tensor(h1.astype(np.int64), device=device)
    last = torch.full((n,), last_claim, device=device, dtype=torch.int64)
    sign = torch.where(engine.truth[last, h0_t, h1_t], 1.0, -1.0)
    if last_claim == engine.n_claims - 1:
        return sign.cpu().numpy()

    # One policy inference per P2 hand, regardless of P1's hand or replicas.
    hand_index = torch.arange(len(engine.hands), device=device)
    unique_history = torch.zeros((len(engine.hands), engine.n_claims), device=device)
    unique_history[:, (first, second, last_claim)] = 1.0
    features = torch.cat((engine.hand_features[hand_index], unique_history), dim=1)
    logits = engine.model[1](features)
    logits[:, 1:].masked_fill_(engine.claim_indices[None, :] <= last_claim, -torch.inf)
    probs = torch.softmax(logits, dim=1)[h1_t]
    call = probs[:, 0]

    if last_claim == engine.n_claims - 2:
        # P2 can only call or raise the final claim; P1 must call that raise.
        final_truth = engine.truth[engine.n_claims - 1, h0_t, h1_t]
        final_call = torch.where(final_truth, -1.0, 1.0)
        return (call * sign + (1.0 - call) * final_call).cpu().numpy()

    draw = torch.as_tensor(uniforms, dtype=torch.float32, device=device)
    active_ids = torch.arange(n, device=device)
    history = torch.zeros((n, engine.n_claims), device=device)
    history[:, (first, second, last_claim)] = 1.0
    mass = 1.0 - call
    result = call * sign

    keep = mass >= 1e-12
    next_probs = probs[keep, 1:]
    thresholds = draw[active_ids[keep], 3] * next_probs.sum(dim=1)
    next_claim = (torch.cumsum(next_probs, dim=1)
                  <= thresholds[:, None]).sum(dim=1).clamp_max(engine.n_claims - 1)
    active_ids = active_ids[keep]
    h0_t = h0_t[keep]
    h1_t = h1_t[keep]
    history = history[keep]
    history.scatter_(1, next_claim[:, None], 1.0)
    last = next_claim
    mass = mass[keep]

    for depth in range(4, engine.n_claims):
        if active_ids.numel() == 0:
            break
        actor = depth & 1
        hand = h1_t if actor else h0_t
        features = torch.cat((engine.hand_features[hand], history), dim=1)
        logits = engine.model[actor](features)
        logits[:, 1:].masked_fill_(
            engine.claim_indices[None, :] <= last[:, None], -torch.inf)
        probs = torch.softmax(logits, dim=1)
        truth = engine.truth[last, h0_t, h1_t]
        sign = torch.where(truth, 1.0, -1.0)
        if actor == 0:
            sign = -sign
        result[active_ids] += mass * probs[:, 0] * sign
        mass *= 1.0 - probs[:, 0]
        keep = (mass >= 1e-12) & (last < engine.n_claims - 1)
        if not bool(keep.any()):
            break
        next_probs = probs[keep, 1:]
        thresholds = draw[active_ids[keep], depth] * next_probs.sum(dim=1)
        next_claim = (torch.cumsum(next_probs, dim=1)
                      <= thresholds[:, None]).sum(dim=1).clamp_max(engine.n_claims - 1)
        active_ids = active_ids[keep]
        h0_t = h0_t[keep]
        h1_t = h1_t[keep]
        history = history[keep]
        history.scatter_(1, next_claim[:, None], 1.0)
        last = next_claim
        mass = mass[keep]
    return result.cpu().numpy()


def elapsed(fn) -> tuple[np.ndarray, float]:
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--j-policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    b = BatchedOpeningRollout(str(args.blueprint), "cuda")
    j = BatchedOpeningRollout(str(args.blueprint), "cuda", opponent=str(args.j_policy))
    _, spec = load_policy(str(args.blueprint))
    pairs, _ = deal_distribution(spec, b.hands)
    h0 = np.repeat(pairs[:, 0].astype(np.uint8), args.reps)
    h1 = np.repeat(pairs[:, 1].astype(np.uint8), args.reps)
    rng = np.random.default_rng(53)
    uniforms = rng.random((len(h0), b.n_claims), dtype=np.float32)
    records = []
    for name, engine in (("B", b), ("J", j)):
        for triple in ((0, 10, 20), (15, 30, 45), (65, 66, 67), (65, 67, 68)):
            claims = np.broadcast_to(np.asarray(triple, dtype=np.uint8),
                                     (len(h0), 3))
            # Warm both paths before timing the second call.
            baseline = lambda: rollout_three_claim_prefix(engine, h0, h1, claims, uniforms)
            grouped = lambda: grouped_first_rollout(engine, h0, h1, triple, uniforms)
            baseline()
            grouped()
            y_base, t_base = elapsed(baseline)
            y_grouped, t_grouped = elapsed(grouped)
            differences = np.abs(y_base - y_grouped)
            max_diff = float(np.max(differences))
            record = {"policy": name, "claims": triple,
                      "hand_pairs": len(pairs), "rows": len(h0),
                      "baseline_seconds": t_base,
                      "grouped_seconds": t_grouped,
                      "speedup": t_base / t_grouped,
                      "max_abs_payoff_difference": max_diff,
                      "mean_abs_payoff_difference": float(np.mean(differences)),
                      "rows_with_difference_over_1e-4": int(np.count_nonzero(differences > 1e-4))}
            records.append(record)
            print(json.dumps(record), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
