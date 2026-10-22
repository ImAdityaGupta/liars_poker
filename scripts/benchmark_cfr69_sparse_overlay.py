"""Compare legacy first-response dictionary and GPU table lookup on M08."""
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
from scripts.benchmark_cfr69_opening_rollouts import (
    BatchedOpeningRollout, deal_distribution,
)
from scripts.cfr69_sparse_third import DenseFirstResponseOverlay, empty_overlay
from scripts.evaluate_cfr69_nested_first import load_snapshot, sample_opening


def run(args):
    torch.set_num_threads(1)
    engine = BatchedOpeningRollout(str(args.blueprint), args.device)
    policy, spec = load_policy(str(args.blueprint))
    n, k = len(engine.hands), engine.n_claims
    opening, rows = load_snapshot(args.snapshot, n, k)
    first = DenseFirstResponseOverlay(np.load(args.snapshot / "response.npy"),
                                      claim_count=k, hand_count=n, device=args.device)
    third = empty_overlay(k, n, args.device)
    pairs, weights = deal_distribution(spec, engine.hands)
    rng = np.random.default_rng(args.seed)
    sampled = pairs[rng.choice(len(pairs), size=args.games, p=weights)]
    h0 = sampled[:, 0].astype(np.uint8)
    h1 = sampled[:, 1].astype(np.uint8)
    c = sample_opening(opening, h0, rng.random(args.games))
    draw = rng.random((args.games, k), dtype=np.float32)
    outputs = {}
    for label in ("legacy_dictionary", "gpu_first", "gpu_first_third",
                  "gpu_first_discovery"):
        times = []
        result = None
        for _ in range(args.repeats):
            mass = {} if label == "gpu_first_discovery" else None
            started = time.perf_counter()
            chunks = []
            for start in range(0, args.games, args.batch):
                stop = min(start+args.batch, args.games)
                chunks.append(engine.run(
                    h0[start:stop], h1[start:stop], c[start:stop], draw[start:stop],
                    p1_response_rows=rows if label == "legacy_dictionary" else None,
                    p1_first_overlay=first if label != "legacy_dictionary" else None,
                    p1_third_overlay=third if label in ("gpu_first_third",
                                                     "gpu_first_discovery") else None,
                    third_root_mass=mass))
            if args.device == "cuda":
                torch.cuda.synchronize()
            times.append(time.perf_counter()-started)
            result = np.concatenate(chunks)
        outputs[label] = {"seconds": times,
                          "mean_seconds": float(np.mean(times)),
                          "max_difference_vs_legacy": (
                              0.0 if "legacy_dictionary" not in outputs else
                              float(np.max(np.abs(result-baseline)))),
                          "discovered_roots": len(mass) if mass is not None else None}
        if label == "legacy_dictionary":
            baseline = result
        print(json.dumps({"path": label, **outputs[label]}), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(outputs, indent=2), encoding="utf-8")
    return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--games", type=int, default=8192)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261022)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
