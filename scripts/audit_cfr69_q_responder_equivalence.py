"""Compare Q continuation-column responder choices to the evaluation responder."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.build_cfr69_p2_p1_d1_column import (
    FirstReplyBPolicy, GPUFeatureFirstReplyBR, VectorizedFirstReplyBR,
)
from scripts.evaluate_cfr69_p2_fresh_p1_d1 import CustomBatchedBR


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    args = parser.parse_args()
    policy = FirstReplyBPolicy(args.blueprint, args.snapshot)
    reference = CustomBatchedBR(policy, depth=1, cache_size=8000)
    vector = VectorizedFirstReplyBR(policy, depth=1, cache_size=8000,
                                    max_batch_histories=128)
    gpu = GPUFeatureFirstReplyBR(policy, depth=1, cache_size=8000,
                                 max_batch_histories=128)
    for responder in (vector, gpu):
        responder.choice_kernel = "native"
    # P1 acts after an even number of public claims. The continuation builder
    # first invokes the responder after four claims, while full evaluation
    # also invokes it after two and at the empty opening.
    histories = [(1 << c) | (1 << r) for c, r in
                  ((3, 9), (8, 14), (10, 17), (12, 21), (18, 31))]
    histories += [(1 << c) | (1 << r) | (1 << a) | (1 << b)
                  for c, r, a, b in
                  ((3, 9, 12, 18), (8, 14, 20, 25),
                   (10, 17, 24, 31), (12, 21, 26, 40))]
    hands = np.arange(policy.n)
    mismatches = {}
    for label, responder in (("vector", vector), ("gpu", gpu)):
        errors = []
        for hid in histories:
            left = reference.depth_one_choices_many(
                [hid] * policy.n, hands, 0, history_batch_size=32)
            right = responder.depth_one_choices_many(
                [hid] * policy.n, hands, 0, history_batch_size=32)
            unequal = np.flatnonzero(left != right)
            if len(unequal):
                errors.append({"history": hid, "hands": unequal.tolist(),
                               "reference": left[unequal].tolist(),
                               "optimized": right[unequal].tolist()})
        mismatches[label] = errors
    for c in (3, 8, 10, 12, 18, 28):
        hid = 1 << c
        policy.prefetch([hid])
        if not np.array_equal(policy.probabilities_for_hid(hid), policy.first[c]):
            raise AssertionError(f"Saved first reply not substituted at {c}")
    print(json.dumps({"histories": len(histories), "hands": policy.n,
                      "mismatches": mismatches,
                      "first_reply_substitution": "exact"}), flush=True)


if __name__ == "__main__":
    main()
