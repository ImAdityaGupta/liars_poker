"""Time B and receding-D1 continuations at a depth-two attacker's leaf.

This is a cost pilot, not a best-response score. The supplied public history
ends at a P1 claim. P1 follows B thereafter; sampled hand pairs are
chance-weighted. A three-claim leaf is the D1 horizon; a five-claim leaf is
the D2 horizon.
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
from scripts.cfr69_continuation_service import ContinuationValueService
from scripts.evaluate_cfr69_nested_first import load_snapshot
from scripts.run_cfr69_guarded_first_response import OverlayResponder


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--history", type=int, nargs="+", default=(10, 11, 26, 31, 40))
    ap.add_argument("--pairs", type=int, default=256)
    ap.add_argument("--reps", type=int, nargs="+", default=(4, 16))
    ap.add_argument("--seed", type=int, default=20261023)
    args = ap.parse_args()
    if args.pairs < 1 or not args.reps or min(args.reps) < 2:
        ap.error("Expected positive pair count and at least two repetitions")
    if (len(args.history) not in (3, 5)
            or not all(a < b for a, b in zip(args.history, args.history[1:]))):
        ap.error("Expected three or five increasing claims")
    torch.set_num_threads(1)
    started = time.perf_counter()
    base, spec = load_policy(str(args.blueprint))
    base.device = torch.device("cuda")
    base.model_p1.to(base.device)
    base.model_p2.to(base.device)
    base.eval()
    b_engine = BatchedOpeningRollout(str(args.blueprint), "cuda")
    d1_engine = BatchedOpeningRollout(str(args.blueprint), "cuda")
    n, k = len(b_engine.hands), b_engine.n_claims
    opening, rows = load_snapshot(args.snapshot, n, k)
    d1_engine.responder = OverlayResponder(base, opening, rows, cache_size=80_000)
    d1_engine.batch_responder = True
    d1_engine.responder_history_batch_size = 32
    init_seconds = time.perf_counter() - started
    pairs, weights = deal_distribution(spec, b_engine.hands)
    rng = np.random.default_rng(args.seed)
    sample = pairs[rng.choice(len(pairs), size=args.pairs, p=weights)]
    h0, h1 = sample[:, 0].astype(np.int64), sample[:, 1].astype(np.int64)
    truth = b_engine.truth[args.history[-1], h0, h1].cpu().numpy()
    result = {"history": args.history, "pairs": args.pairs,
              "initialization_seconds": init_seconds,
              "call_mean_p1": float(np.where(truth, 1.0, -1.0).mean()),
              "measurements": []}
    for reps in args.reps:
        for option in ("B", "D1"):
            service = ContinuationValueService({option: b_engine if option == "B" else d1_engine},
                                               reps=reps, batch_size=131_072,
                                               seed=args.seed + reps)
            began = time.perf_counter()
            values, errors = service.evaluate_dense(tuple(args.history), h0, h1, option)
            elapsed = time.perf_counter() - began
            row = {"option": option, "reps": reps, "seconds": elapsed,
                   "rollout_rows": service.rollout_rows,
                   "mean_p1": float(values.mean()),
                   "mean_leaf_se": float(errors.mean()),
                   "responder_choice_seconds": getattr(d1_engine, "later_choice_s", 0.0)
                   if option == "D1" else None}
            result["measurements"].append(row)
            print(json.dumps(row), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "initialization_seconds": init_seconds}),
          flush=True)


if __name__ == "__main__":
    main()
