"""Time 100-iteration full-suffix late solves at adjacent claim cutoffs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse  # noqa: E402
from liars_poker.serialization import load_policy  # noqa: E402
from scripts.run_cfr69_late_resolve_pilot import LateCFRPlus, root_posterior  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--claims", type=int, nargs="+", default=[60, 59, 58, 57, 56])
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    policy, _ = load_policy(str(args.policy))
    policy.device = torch.device(args.device)
    for model in (policy.model_p1, policy.model_p2):
        model.to(policy.device)
    policy.eval()
    base = BatchedLimitedBestResponse(policy, depth=1, cache_size=12000,
                                      max_batch_histories=128)
    pilot = json.loads(args.pilot.read_text(encoding="utf-8"))
    minimum = min(args.claims)
    candidates = []
    for item in pilot["selected_root_histories"]:
        root = int(item["history"])
        prefix = root ^ (1 << (root.bit_length() - 1))
        if prefix.bit_length() - 1 < minimum:
            candidates.append(prefix)
    if not candidates:
        raise ValueError("No pilot root has a legal prefix below the requested claims")
    prefix = candidates[0]
    print(json.dumps({"event": "prefix", "last_prior_claim": prefix.bit_length() - 1,
                      "claims": args.claims}), flush=True)
    result = {"prefix": prefix, "last_prior_claim": prefix.bit_length() - 1,
              "iterations": args.iterations, "roots": []}
    for claim in args.claims:
        root = prefix | (1 << claim)
        start = time.perf_counter()
        posterior = root_posterior(base, root)
        posterior_s = time.perf_counter() - start
        solver = LateCFRPlus(base, root, posterior)
        start = time.perf_counter()
        solver.solve(args.iterations)
        solve_s = time.perf_counter() - start
        record = {"claim": claim, "suffix_states": solver.H,
                  "posterior_s": posterior_s, "solve_s": solve_s}
        result["roots"].append(record)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps({"event": "benchmark", **record}), flush=True)


if __name__ == "__main__":
    main()
