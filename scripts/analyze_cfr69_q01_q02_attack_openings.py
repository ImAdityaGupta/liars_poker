"""Compare the opening choices of fresh P1 D1 responders to Q01 and Q02."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.benchmark_cfr69_opening_rollouts import deal_distribution
from scripts.build_cfr69_p2_p1_d1_column import FirstReplyBPolicy
from scripts.evaluate_cfr69_p2_fresh_p1_d1 import CustomBatchedBR


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--q01", type=Path, required=True)
    ap.add_argument("--q02", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)

    policies = [FirstReplyBPolicy(args.blueprint, path, prefetch_histories=128)
                for path in (args.q01, args.q02)]
    n = policies[0].n
    responders = [CustomBatchedBR(policy, depth=1, cache_size=8000)
                  for policy in policies]
    choices = [br.depth_one_choices_many([0]*n, np.arange(n), 0,
                                         history_batch_size=32)
               for br in responders]
    if any(np.any(c < 0) for c in choices):
        raise AssertionError("P1 opening responder must raise")

    pairs, weights = deal_distribution(policies[0].spec, responders[0].hands)
    h0, h1 = pairs[:, 0], pairs[:, 1]
    first1, first2 = np.asarray(policies[0].first), np.asarray(policies[1].first)
    by_reference = {}
    for label, opening in (("q01_attacker", choices[0][h0]),
                           ("q02_attacker", choices[1][h0])):
        rows1 = first1[opening, h1]
        rows2 = first2[opening, h1]
        tv = np.abs(rows1-rows2).sum(axis=1)/2
        masses = np.bincount(opening, weights=weights, minlength=69)
        by_reference[label] = {
            "weighted_reply_tv": float(weights @ tv),
            "q01_call_probability": float(weights @ rows1[:, 0]),
            "q02_call_probability": float(weights @ rows2[:, 0]),
            "opening_mass": masses.tolist(),
            "top_openings": [
                {"claim": int(i), "mass": float(masses[i])}
                for i in np.argsort(masses)[::-1][:12]],
        }
    result = {
        "p1_hands_changing_opening": int(np.count_nonzero(choices[0] != choices[1])),
        "p1_total_hands": n,
        "q01_openings_by_hand": choices[0].tolist(),
        "q02_openings_by_hand": choices[1].tolist(),
        "by_reference": by_reference,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"hands_changing_opening": result["p1_hands_changing_opening"],
                      "by_reference": by_reference}))


if __name__ == "__main__":
    main()
