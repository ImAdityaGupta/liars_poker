"""Compare grouped depth-one responses and rollout values with scalar choices."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout
from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor
from liars_poker.serialization import load_policy


def run(args):
    old = BatchedOpeningRollout(str(args.base), args.device, depth1_responder=True)
    new = BatchedOpeningRollout(str(args.base), args.device, depth1_responder=True,
                                batch_responder=True,
                                responder_history_batch_size=args.history_batch_size)
    rng = np.random.default_rng(args.seed)
    histories = []
    hands = []
    for _ in range(24):
        count = int(rng.choice([1, 3]))
        claims = rng.choice(25, size=count, replace=False)
        hid = sum(1 << int(claim) for claim in claims)
        for hand in rng.choice(len(old.hands), size=4, replace=False):
            histories.append(hid)
            hands.append(int(hand))
    start = time.perf_counter()
    expected = np.asarray([old.responder._choice(hid, hand, 1)
                           for hid, hand in zip(histories, hands)])
    old_s = time.perf_counter() - start
    start = time.perf_counter()
    actual = new.responder.depth_one_choices_many(histories, hands, 1)
    new_s = time.perf_counter() - start
    print(json.dumps({"choice_count": len(hands), "choice_mismatches": int(np.sum(expected != actual)),
                      "scalar_choice_s": old_s, "grouped_choice_s": new_s,
                      "scalar_network_rows": old.responder.network_rows,
                      "grouped_network_rows": new.responder.network_rows}), flush=True)
    if np.any(expected != actual):
        raise AssertionError("Grouped responder choices differ")

    _, spec = load_policy(str(args.base))
    pair_weight = np.asarray([[adjustment_factor(spec, (), first)
                               * adjustment_factor(spec, first, second)
                               for second in old.hands] for first in old.hands])
    pairs = np.argwhere(pair_weight > 0)
    if args.pairs:
        pairs = pairs[:args.pairs]
    uniforms = np.random.default_rng(args.seed).random(
        (len(pairs), old.n_claims), dtype=np.float32)
    outputs = []
    engines = [old] + [BatchedOpeningRollout(
        str(args.base), args.device, depth1_responder=True,
        batch_responder=True, responder_history_batch_size=size)
        for size in args.history_batch_sizes]
    for engine in engines:
        values = []
        start = time.perf_counter()
        for first in range(0, len(pairs), args.batch_size):
            block = pairs[first:first + args.batch_size]
            values.append(engine.run(block[:, 0].astype(np.uint8),
                                     block[:, 1].astype(np.uint8),
                                     np.full(len(block), args.opening, dtype=np.uint8),
                                     uniforms[first:first + args.batch_size]))
        outputs.append(np.concatenate(values))
        print(json.dumps({"mode": "grouped" if engine.batch_responder else "scalar",
                          "history_batch_size": engine.responder_history_batch_size,
                          "pairs": len(pairs), "elapsed_s": time.perf_counter() - start,
                          "later_unique": engine.later_unique,
                          "network_rows": engine.responder.network_rows,
                          "network_query_s": engine.responder.network_query_s,
                          "network_queries": engine.responder.network_queries,
                          "root_choice_s": engine.root_choice_s,
                          "later_choice_s": engine.later_choice_s}), flush=True)
    for index, candidate in enumerate(outputs[1:]):
        diff = np.abs(outputs[0] - candidate)
        print(json.dumps({"history_batch_size": args.history_batch_sizes[index],
                          "max_value_diff": float(diff.max()),
                          "mean_value_diff": float(diff.mean()),
                          "different_values_gt_1e-5": int(np.sum(diff > 1e-5))}), flush=True)
        if np.any(diff > 1e-5):
            raise AssertionError("Grouped responder rollout values differ")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--opening", type=int, default=0)
    parser.add_argument("--pairs", type=int, default=14160)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--history-batch-size", type=int, default=32)
    parser.add_argument("--history-batch-sizes", type=lambda s: [int(x) for x in s.split(",")],
                        default=[32])
    parser.add_argument("--seed", type=int, default=604091)
    run(parser.parse_args())
