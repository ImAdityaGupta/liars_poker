"""Project a complete three-claim leaf-table build from fixed-history GPU batches."""
from __future__ import annotations

import argparse
from collections import defaultdict
from math import comb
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
from scripts.benchmark_cfr69_grouped_leaf_rollouts import grouped_first_rollout
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--j-policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=4)
    parser.add_argument("--histories-per-last", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(1)
    engines = {"B": BatchedOpeningRollout(str(args.blueprint), "cuda"),
               "J": BatchedOpeningRollout(str(args.blueprint), "cuda",
                                          opponent=str(args.j_policy))}
    _, spec = load_policy(str(args.blueprint))
    pairs, _ = deal_distribution(spec, engines["B"].hands)
    h0 = np.repeat(pairs[:, 0].astype(np.uint8), args.reps)
    h1 = np.repeat(pairs[:, 1].astype(np.uint8), args.reps)
    rng = np.random.default_rng(781)
    uniforms = rng.random((len(h0), engines["B"].n_claims), dtype=np.float32)
    records = []
    for last in range(2, engines["B"].n_claims):
        for sample in range(min(args.histories_per_last, comb(last, 2))):
            first, second = sorted(rng.choice(last, size=2, replace=False).tolist())
            triple = (first, second, last)
            for name, engine in engines.items():
                torch.cuda.synchronize()
                started = time.perf_counter()
                value = grouped_first_rollout(engine, h0, h1, triple, uniforms)
                torch.cuda.synchronize()
                records.append({"policy": name, "claims": triple,
                                "last": last, "seconds": time.perf_counter() - started,
                                "mean_value": float(value.mean())})
        if last % 10 == 0 or last == engines["B"].n_claims - 1:
            print(f"timed last claim {last}", flush=True)
    summary = {"pairs": len(pairs), "reps": args.reps,
               "history_count": comb(engines["B"].n_claims, 3),
               "per_option": {}, "sample_count": len(records)}
    for name in engines:
        by_last = defaultdict(list)
        for row in records:
            if row["policy"] == name:
                by_last[row["last"]].append(row["seconds"])
        summary["per_option"][name] = {
            "projected_compute_seconds": float(sum(
                comb(last, 2) * np.mean(by_last[last]) for last in by_last)),
            "per_last": {str(last): {"sampled_seconds": by_last[last],
                                     "public_histories": comb(last, 2)}
                         for last in by_last},
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({name: data["projected_compute_seconds"]
                      for name, data in summary["per_option"].items()}))


if __name__ == "__main__":
    main()
