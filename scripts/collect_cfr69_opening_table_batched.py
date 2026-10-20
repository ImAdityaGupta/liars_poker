"""Collect paired, tabular opening-leaf returns with batched GPU inference.

P1 follows the pinned blueprint after a forced opening; P2 follows either the
same blueprint or a separately supplied neural policy. Every legal hand pair
and opening is sampled with identical uniforms across separately run options.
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout


def policy_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for name in ("metadata.json", "blobs.npz"):
        digest.update((path / name).read_bytes())
    return digest.hexdigest()


def atomic_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temporary.replace(path)


def run(args):
    if args.reps < 1 or args.batch_size < 1:
        raise ValueError("reps and batch size must be positive")
    if args.depth1_responder and args.opponent is not None:
        raise ValueError("Depth-one responder and fixed opponent are exclusive")
    engine = BatchedOpeningRollout(str(args.base), args.device,
                                   str(args.opponent) if args.opponent else None,
                                   args.depth1_responder, args.batch_responder,
                                   args.responder_history_batch_size,
                                   (np.load(args.opening_policy)
                                    if args.opening_policy else None))
    start_claim = args.opening_start
    stop_claim = args.opening_stop if args.opening_stop is not None else engine.n_claims
    if not (0 <= start_claim < stop_claim <= engine.n_claims):
        raise ValueError("Invalid opening range")
    hands = engine.hands
    # The policy is loaded in the engine; the spec is needed only for exact deal weights.
    from liars_poker.serialization import load_policy
    _, spec = load_policy(str(args.base))
    pair_weight = np.asarray([
        [adjustment_factor(spec, (), first) * adjustment_factor(spec, first, second)
         for second in hands] for first in hands], dtype=np.float64)
    pairs = np.argwhere(pair_weight > 0).astype(np.uint8)
    chance = pair_weight / pair_weight.sum()
    h0, h1 = pairs[:, 0], pairs[:, 1]
    args.output.mkdir(parents=True, exist_ok=True)
    raw_path = args.output / "raw_values.npy"
    status_path = args.output / "status.json"
    base_hash = policy_hash(args.base)
    opening_policy_hash = (hashlib.sha256(args.opening_policy.read_bytes()).hexdigest()
                           if args.opening_policy else None)
    other_hash = ("depth1-vs-" + base_hash if args.depth1_responder else
                  policy_hash(args.opponent) if args.opponent else base_hash)
    manifest = {"base_hash": base_hash, "opponent_hash": other_hash,
                "reps": args.reps, "batch_size": args.batch_size,
                "seed": args.seed, "opening_start": start_claim,
                "opening_stop": stop_claim, "pair_count": len(pairs),
                "device": args.device,
                "depth1_responder": args.depth1_responder,
                "batch_responder": args.batch_responder,
                "responder_history_batch_size": args.responder_history_batch_size,
                "responder_opening_policy_hash": opening_policy_hash}
    if status_path.exists():
        status = json.loads(status_path.read_text(encoding="utf-8"))
        if any(status.get(key) != value for key, value in manifest.items()):
            raise ValueError("Existing output manifest differs from requested run")
        raw = np.lib.format.open_memmap(raw_path, mode="r+")
        if raw.shape != (stop_claim - start_claim, args.reps, len(pairs)):
            raise ValueError("Existing raw value array has wrong shape")
    else:
        raw = np.lib.format.open_memmap(
            raw_path, mode="w+", dtype=np.float32,
            shape=(stop_claim - start_claim, args.reps, len(pairs)))
        np.save(args.output / "pairs.npy", pairs)
        np.save(args.output / "chance.npy", chance)
        truth = engine.truth.cpu().numpy()
        call = np.full((stop_claim - start_claim, len(hands), len(hands)),
                       np.nan, dtype=np.float32)
        for claim in range(start_claim, stop_claim):
            call[claim - start_claim, h0, h1] = np.where(
                truth[claim, h0, h1], 1.0, -1.0)
        np.save(args.output / "always_call_exact.npy", call)
        status = {**manifest, "completed_openings": 0,
                  "created_utc": datetime.now(timezone.utc).isoformat()}
        atomic_json(status_path, status)
    started = time.perf_counter()
    for local_claim in range(status["completed_openings"], stop_claim - start_claim):
        claim = start_claim + local_claim
        opening = np.full(len(pairs), claim, dtype=np.uint8)
        for rep in range(args.reps):
            rng = np.random.default_rng(np.random.SeedSequence([args.seed, claim, rep]))
            uniforms = rng.random((len(pairs), engine.n_claims), dtype=np.float32)
            for first in range(0, len(pairs), args.batch_size):
                last = min(first + args.batch_size, len(pairs))
                raw[local_claim, rep, first:last] = engine.run(
                    h0[first:last], h1[first:last], opening[first:last],
                    uniforms[first:last])
        raw.flush()
        status["completed_openings"] = local_claim + 1
        status["elapsed_s_this_invocation"] = time.perf_counter() - started
        status["responder_root_choice_s"] = engine.root_choice_s
        status["responder_later_choice_s"] = engine.later_choice_s
        status["responder_later_visits"] = engine.later_visits
        status["responder_later_unique"] = engine.later_unique
        status["responder_network_rows"] = (engine.responder.network_rows
                                             if engine.responder is not None else 0)
        status["responder_network_query_s"] = (engine.responder.network_query_s
                                                if engine.responder is not None else 0)
        status["responder_network_queries"] = (engine.responder.network_queries
                                                if engine.responder is not None else 0)
        status["updated_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_json(status_path, status)
        print(json.dumps({"completed_openings": local_claim + 1,
                          "total_openings": stop_claim - start_claim,
                          "elapsed_s": round(status["elapsed_s_this_invocation"], 2),
                          "later_unique": engine.later_unique}),
              flush=True)
    mean_by_pair = np.asarray(raw, dtype=np.float64).mean(axis=1)
    table = np.full((stop_claim - start_claim, len(hands), len(hands)),
                    np.nan, dtype=np.float32)
    table[:, h0, h1] = mean_by_pair.astype(np.float32)
    np.save(args.output / "values.npy", table)
    status["status"] = "complete"
    status["rollouts"] = (stop_claim - start_claim) * args.reps * len(pairs)
    status["elapsed_s_this_invocation"] = time.perf_counter() - started
    atomic_json(status_path, status)
    print(json.dumps({"status": "complete", "rollouts": status["rollouts"],
                      "elapsed_s": status["elapsed_s_this_invocation"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--opponent", type=Path)
    parser.add_argument("--depth1-responder", action="store_true")
    parser.add_argument("--batch-responder", action="store_true")
    parser.add_argument("--responder-history-batch-size", type=int, default=32)
    parser.add_argument("--opening-policy", type=Path,
                        help="P1 opening distribution by hand for depth-one beliefs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=604091)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--opening-start", type=int, default=0)
    parser.add_argument("--opening-stop", type=int)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    run(parser.parse_args())
