"""Exact chance-weighted first-response root distribution versus a frozen D1 P2 responder."""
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

from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.infoset import CALL
from liars_poker.serialization import load_policy


def main(args):
    torch.set_num_threads(1)
    policy, spec = load_policy(str(args.base))
    policy.device = torch.device("cuda")
    policy.model_p1.to(policy.device)
    policy.model_p2.to(policy.device)
    policy.eval()
    opening = np.load(args.opening_policy)
    responder = BatchedLimitedBestResponse(
        policy, depth=1, root_probabilities=opening)
    other = None
    if args.opponent is not None:
        other_policy, other_spec = load_policy(str(args.opponent))
        if other_spec != spec:
            raise ValueError("Opponent game spec differs from blueprint")
        other_policy.device = torch.device("cuda")
        other_policy.model_p1.to(other_policy.device)
        other_policy.model_p2.to(other_policy.device)
        other_policy.eval()
        other = BatchedLimitedBestResponse(other_policy, depth=1)
    hands = responder.hands
    deal = np.asarray([
        [adjustment_factor(spec, (), h1) * adjustment_factor(spec, h1, h2)
         for h2 in hands] for h1 in hands
    ], dtype=np.float64)
    deal /= deal.sum()
    root_mass = np.zeros((responder.k, responder.k), dtype=np.float64)
    call_mass = 0.0
    started = time.perf_counter()
    for c in range(responder.k):
        if not np.any(opening[:, c] > 0):
            continue
        h2_mass = (deal * opening[:, c, None]).sum(axis=0)
        if other is None:
            choices = responder.depth_one_choices_many(
                [1 << c] * len(hands), np.arange(len(hands)), 1,
                history_batch_size=args.history_batch)
            call_mass += float(h2_mass[choices == CALL].sum())
            raises = choices != CALL
            np.add.at(root_mass[c], choices[raises], h2_mass[raises])
        else:
            row = other._probs(1 << c)
            call_mass += float(h2_mass @ row[:, 0])
            root_mass[c, c + 1:] = h2_mass @ row[:, c + 2:]
    elapsed = time.perf_counter() - started
    ranked = [(c, r, float(root_mass[c, r]))
              for c in range(responder.k) for r in range(c + 1, responder.k)
              if root_mass[c, r] > 0]
    ranked.sort(key=lambda row: row[2], reverse=True)
    raised_mass = float(root_mass.sum())
    supported_pairs = np.asarray([
        int(np.count_nonzero((deal > 0) & (opening[:, c, None] > 0)))
        for c in range(responder.k)
    ])
    work_rows = lambda c, r: (responder.k - 1 - r) * int(supported_pairs[c])
    all_work_rows = sum(work_rows(c, r) for c in range(responder.k)
                        for r in range(c + 1, responder.k))
    coverage = {}
    for count in (10, 25, 50, 100, 200, 500, 1000):
        covered = sum(row[2] for row in ranked[:count])
        work = sum(work_rows(c, r) for c, r, _ in ranked[:count])
        coverage[str(count)] = {"game_mass": covered,
                                "fraction_of_raised_games": covered / raised_mass,
                                "raised_leaf_rows": work,
                                "fraction_of_full_leaf_rows": work / all_work_rows}
    report = {"opponent": str(args.opponent) if args.opponent else "R22",
              "elapsed_seconds": elapsed, "p2_call_mass": call_mass,
              "p2_raise_mass": raised_mass,
              "total_mass": call_mass + raised_mass,
              "all_root_raised_leaf_rows": all_work_rows,
              "nonzero_roots": len(ranked), "coverage": coverage,
              "top_roots": [{"c": c, "r": r, "game_mass": mass}
                            for c, r, mass in ranked[:30]],
              "all_roots": [{"c": c, "r": r, "game_mass": mass,
                             "raised_leaf_rows": work_rows(c, r)}
                            for c, r, mass in ranked],
              "opponent_network_rows": (other or responder).network_rows,
              "opponent_network_query_seconds": (other or responder).network_query_s}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--opening-policy", type=Path, required=True)
    parser.add_argument("--opponent", type=Path,
                        help="Fixed P2 policy; omit for the P22+B depth-one responder")
    parser.add_argument("--history-batch", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
