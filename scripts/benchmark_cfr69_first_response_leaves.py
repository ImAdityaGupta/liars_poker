"""Time on-demand rollout values after P1's second claim in the 69-claim game.

This is a measurement tool, not a resolver. It reuses the existing batched
opening-rollout engine and starts it from public history (c, r, a), where P1
made c, P2 made r, and P1 just made a. P1 follows the blueprint thereafter.
"""
from __future__ import annotations

import argparse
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

from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.infoset import CALL
from liars_poker.serialization import load_policy


@torch.inference_mode()
def run_prefix(engine: BatchedOpeningRollout, h0: np.ndarray, h1: np.ndarray,
               c: int, r: int, a: np.ndarray, uniforms: np.ndarray,
               responder_first_only: bool = False,
               first_choices_by_claim: torch.Tensor | None = None,
               responder_seat: int = 1,
               first_p2_rows: torch.Tensor | None = None,
               reuse_p2_rows: bool = False,
               p2_forward_batch: int = 0) -> np.ndarray:
    """Expected payoff over CALL choices; sample only continuing claims."""
    device = engine.device
    h0_t = torch.as_tensor(h0.astype(np.int64), device=device)
    h1_t = torch.as_tensor(h1.astype(np.int64), device=device)
    last = torch.as_tensor(a.astype(np.int64), device=device)
    draw = torch.as_tensor(uniforms, dtype=torch.float32, device=device)
    active_ids = torch.arange(len(h0), device=device)
    history = torch.zeros((len(h0), engine.n_claims), dtype=torch.float32, device=device)
    history[:, c] = 1.0
    history[:, r] = 1.0
    history.scatter_(1, last[:, None], 1.0)
    mass = torch.ones(len(h0), device=device)
    result = torch.zeros(len(h0), device=device)
    for depth in range(3, engine.n_claims):
        if active_ids.numel() == 0:
            break
        actor = depth & 1  # After three claims, P2 acts first.
        hand = h1_t if actor else h0_t
        use_responder = actor == responder_seat and engine.responder is not None and (
            not responder_first_only or depth == 3)
        if use_responder:
            # This is a later P2 infoset, not P2's initial reply to P1's opener.
            if depth == (3 if responder_seat == 1 else 4) and first_choices_by_claim is not None:
                choices = first_choices_by_claim[last, hand]
            else:
                choices = engine._response_actions(history, last, hand, depth - 1,
                                                    seat=responder_seat)
            call = (choices == CALL).float()
        else:
            if actor == 1 and depth == 3 and first_p2_rows is not None:
                probs = first_p2_rows[hand]
            else:
                probs = (engine.shared_p2_probabilities(history, hand)
                         if actor == 1 and reuse_p2_rows else None)
                if probs is None:
                    features = torch.cat((engine.hand_features[hand], history), dim=1)
                    if actor == 1 and p2_forward_batch > 0:
                        logits = torch.cat([
                            engine.model[actor](features[at:at + p2_forward_batch])
                            for at in range(0, len(features), p2_forward_batch)
                        ], dim=0)
                    else:
                        logits = engine.model[actor](features)
                    legal = engine.claim_indices[None, :] > last[:, None]
                    logits[:, 1:].masked_fill_(~legal, -torch.inf)
                    probs = torch.softmax(logits, dim=1)
            call = probs[:, 0]
        claim_true = engine.truth[last, h0_t, h1_t]
        sign = torch.where(claim_true, 1.0, -1.0)
        if actor == 0:
            sign = -sign
        result[active_ids] += mass * call * sign
        mass *= 1.0 - call
        keep = (mass >= 1e-12) & (last < engine.n_claims - 1)
        if not bool(keep.any()):
            break
        if use_responder:
            next_claim = choices[keep]
        else:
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


def scalar_prefix(base: BatchedLimitedBestResponse, other: BatchedLimitedBestResponse,
                  h0: int, h1: int, c: int, r: int, a: int,
                  uniforms: np.ndarray, responder=None,
                  responder_first_only: bool = False) -> float:
    history = (1 << c) | (1 << r) | (1 << a)
    mass = 1.0
    result = 0.0
    for depth in range(3, base.k):
        actor = depth & 1
        claim = history.bit_length() - 1
        truth = bool(base.truth[claim][h0, h1])
        if actor and responder is not None and (not responder_first_only or depth == 3):
            choice = responder._choice(history, h1, 1)
            if choice == CALL:
                result += mass * (1.0 if truth else -1.0)
                break
            history |= 1 << choice
            continue
        source = other if actor else base
        row = source._probs(history)[h1 if actor else h0]
        call = 1.0 if claim == base.k - 1 else float(row[0])
        result += mass * call * ((1.0 if truth else -1.0) if actor else
                                 (-1.0 if truth else 1.0))
        mass *= 1.0 - call
        if mass < 1e-12 or claim == base.k - 1:
            break
        claims = np.arange(claim + 1, base.k, dtype=np.int64)
        weights = np.asarray(row[claims + 1], dtype=np.float64)
        total = float(weights.sum())
        if total <= 0:
            raise ValueError("No continuing action mass")
        pos = min(int(np.searchsorted(np.cumsum(weights),
                                      uniforms[depth] * total, side="right")),
                  len(claims) - 1)
        history |= 1 << int(claims[pos])
    return result


def inputs(base_path: Path, count: int, seed: int, c: int, r: int,
           fixed_a: int | None, opening: np.ndarray | None,
           enumerate_pairs: bool):
    policy, spec = load_policy(str(base_path))
    br = BatchedLimitedBestResponse(policy, depth=1)
    pairs, weights = deal_distribution(spec, br.hands)
    rng = np.random.default_rng(seed)
    if enumerate_pairs:
        if opening is not None:
            pairs = pairs[opening[pairs[:, 0], c] > 0]
        actions = (np.arange(r + 1, br.k, dtype=np.uint8) if fixed_a is None
                   else np.asarray([fixed_a], dtype=np.uint8))
        h0 = np.tile(pairs[:, 0], len(actions)).astype(np.uint8)
        h1 = np.tile(pairs[:, 1], len(actions)).astype(np.uint8)
        a = np.repeat(actions, len(pairs)).astype(np.uint8)
        uniforms = rng.random((len(a), br.k), dtype=np.float32)
        return h0, h1, a, uniforms
    if opening is not None:
        weights = weights * opening[pairs[:, 0], c]
        if weights.sum() <= 0:
            raise ValueError(f"P22 gives opening claim {c} zero chance mass")
        weights = weights / weights.sum()
    picked = pairs[rng.choice(len(pairs), size=count, p=weights)]
    if fixed_a is None:
        a = rng.integers(r + 1, br.k, size=count, dtype=np.uint8)
    else:
        a = np.full(count, fixed_a, dtype=np.uint8)
    uniforms = rng.random((count, br.k), dtype=np.float32)
    return picked[:, 0].astype(np.uint8), picked[:, 1].astype(np.uint8), a, uniforms


def main(args):
    if args.responder_first_only and not args.depth1_responder:
        raise ValueError("--responder-first-only requires --depth1-responder")
    setup_start = time.perf_counter()
    opening = np.load(args.opening_policy) if args.opening_policy else None
    engine = BatchedOpeningRollout(
        str(args.base), "cuda", opponent=str(args.opponent) if args.opponent else None,
        depth1_responder=args.depth1_responder,
        batch_responder=args.depth1_responder,
        responder_history_batch_size=args.responder_history_batch,
        responder_opening_policy=opening,
    )
    setup_s = time.perf_counter() - setup_start
    cache_loaded = 0
    cache_load_s = 0.0
    cache_source = None
    if args.choice_cache is not None:
        if not args.depth1_responder:
            raise ValueError("--choice-cache requires --depth1-responder")
        if args.opening_policy is None:
            raise ValueError("--choice-cache requires --opening-policy")
        digest = hashlib.sha256()
        for source in (args.base / "metadata.json", args.base / "blobs.npz",
                       args.opening_policy):
            digest.update(source.read_bytes())
        cache_source = digest.hexdigest()
        if args.choice_cache.exists():
            started = time.perf_counter()
            saved = json.loads(args.choice_cache.read_text(encoding="utf-8"))
            if saved["source_sha256"] != cache_source:
                raise ValueError("Responder choice cache source hash mismatch")
            engine.later_choices = {
                (int(hid), int(hand)): int(action)
                for hid, hand, action in saved["choices"]
            }
            cache_loaded = len(engine.later_choices)
            cache_load_s = time.perf_counter() - started
    if not 0 <= args.c < args.r < engine.n_claims - 1:
        raise ValueError("Require 0 <= c < r < final claim")
    if args.a is not None and not args.r < args.a < engine.n_claims:
        raise ValueError("Forced a must be a legal raise after r")
    h0, h1, a, uniforms = inputs(args.base, args.rows, args.seed, args.c, args.r,
                                 args.a, opening, args.enumerate_pairs)
    args.rows = len(h0)
    warm_n = min(args.warmup_rows, args.rows)
    run_prefix(engine, h0[:warm_n], h1[:warm_n], args.c, args.r,
               a[:warm_n], uniforms[:warm_n], args.responder_first_only)
    torch.cuda.synchronize()
    trials = []
    first_result = None
    for batch in args.batch_sizes:
        torch.cuda.reset_peak_memory_stats()
        result = np.empty(args.rows, dtype=np.float32)
        start = time.perf_counter()
        for lo in range(0, args.rows, batch):
            hi = min(args.rows, lo + batch)
            result[lo:hi] = run_prefix(engine, h0[lo:hi], h1[lo:hi],
                                       args.c, args.r, a[lo:hi], uniforms[lo:hi],
                                       args.responder_first_only)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if first_result is None:
            first_result = result.copy()
        trials.append({
            "batch_size": batch,
            "rows": args.rows,
            "seconds": elapsed,
            "rows_per_second": args.rows / elapsed,
            "mean_p1_payoff": float(result.mean()),
            "max_abs_difference_from_first_batch": float(np.max(np.abs(result-first_result))),
            "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_cuda_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        })
        print(json.dumps({"trial": trials[-1]}), flush=True)

    independent_reps = []
    rng = np.random.default_rng(args.seed + 1)
    if args.independent_reps:
        batch = max(args.batch_sizes)
        for rep in range(args.independent_reps):
            new_uniforms = rng.random(uniforms.shape, dtype=np.float32)
            prev_unique = engine.later_unique
            prev_network_rows = engine.responder.network_rows if engine.responder else 0
            start = time.perf_counter()
            for lo in range(0, args.rows, batch):
                hi = min(args.rows, lo + batch)
                run_prefix(engine, h0[lo:hi], h1[lo:hi], args.c, args.r,
                           a[lo:hi], new_uniforms[lo:hi],
                           args.responder_first_only)
            torch.cuda.synchronize()
            row = {
                "replicate": rep + 1,
                "seconds": time.perf_counter() - start,
                "new_responder_choices": engine.later_unique - prev_unique,
                "new_responder_network_rows": (
                    engine.responder.network_rows - prev_network_rows
                    if engine.responder else 0),
            }
            independent_reps.append(row)
            print(json.dumps({"independent_replicate": row}), flush=True)

    scalar_error = None
    if args.scalar_check:
        base = BatchedLimitedBestResponse(engine.responder.opponent if engine.responder
                                          else load_policy(str(args.base))[0], depth=1)
        if args.depth1_responder:
            base = engine.responder
            other = base
            responder = base
        elif args.opponent:
            other = BatchedLimitedBestResponse(load_policy(str(args.opponent))[0], depth=1)
            responder = None
        else:
            other = base
            responder = None
        n = min(args.scalar_check, args.rows)
        scalar = np.asarray([
            scalar_prefix(base, other, int(h0[i]), int(h1[i]), args.c, args.r,
                          int(a[i]), uniforms[i], responder,
                          args.responder_first_only)
            for i in range(n)
        ])
        scalar_error = float(np.max(np.abs(scalar - first_result[:n])))
        if scalar_error > 2e-3:
            raise AssertionError(f"Scalar/batch mismatch: {scalar_error}")

    report = {
        "base": str(args.base), "opponent": str(args.opponent) if args.opponent else None,
        "depth1_responder": args.depth1_responder,
        "responder_first_only": args.responder_first_only,
        "choice_cache_loaded": cache_loaded,
        "choice_cache_load_seconds": cache_load_s,
        "opening_policy": str(args.opening_policy) if args.opening_policy else None,
        "c": args.c, "r": args.r, "fixed_a": args.a,
        "rows": args.rows, "enumerate_pairs": args.enumerate_pairs,
        "seed": args.seed, "setup_seconds": setup_s,
        "warmup_rows": warm_n, "scalar_max_abs_error": scalar_error,
        "trials": trials, "independent_replicates": independent_reps,
        "responder_root_choice_seconds": engine.root_choice_s,
        "responder_later_choice_seconds": engine.later_choice_s,
        "responder_later_unique": engine.later_unique,
        "responder_network_query_seconds": (
            engine.responder.network_query_s if engine.responder else 0.0),
        "responder_network_queries": (
            engine.responder.network_queries if engine.responder else 0),
        "responder_network_rows": (engine.responder.network_rows if engine.responder else 0),
    }
    if opening is not None:
        policy, spec = load_policy(str(args.base))
        pairs, weights = deal_distribution(spec, engine.hands)
        hand_mass = np.bincount(pairs[:, 0], weights=weights, minlength=len(engine.hands))
        claim_mass = hand_mass @ opening
        top = np.argsort(claim_mass)[::-1][:12]
        report["p22_opening_mass_at_c"] = float(claim_mass[args.c])
        report["p22_top_openings"] = [
            {"claim": int(i), "mass": float(claim_mass[i]),
             "supported_hands": int(np.count_nonzero(opening[:, i]))}
            for i in top
        ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.choice_cache is not None:
        args.choice_cache.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.choice_cache.with_suffix(args.choice_cache.suffix + ".tmp")
        temporary.write_text(json.dumps({
            "source_sha256": cache_source,
            "choices": [[str(hid), int(hand), int(action)]
                        for (hid, hand), action in engine.later_choices.items()],
        }), encoding="utf-8")
        temporary.replace(args.choice_cache)
    print(json.dumps({"report": str(args.output), "scalar_max_abs_error": scalar_error}),
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--opponent", type=Path)
    parser.add_argument("--depth1-responder", action="store_true")
    parser.add_argument("--responder-first-only", action="store_true")
    parser.add_argument("--choice-cache", type=Path)
    parser.add_argument("--opening-policy", type=Path)
    parser.add_argument("--responder-history-batch", type=int, default=32)
    parser.add_argument("--c", type=int, required=True)
    parser.add_argument("--r", type=int, required=True)
    parser.add_argument("--a", type=int)
    parser.add_argument("--rows", type=int, default=32768)
    parser.add_argument("--enumerate-pairs", action="store_true")
    parser.add_argument("--seed", type=int, default=4242)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[4096, 16384, 32768])
    parser.add_argument("--warmup-rows", type=int, default=512)
    parser.add_argument("--independent-reps", type=int, default=0)
    parser.add_argument("--scalar-check", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
