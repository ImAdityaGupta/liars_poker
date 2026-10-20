"""Replay one paired J prefix and inspect its first late resolver decision."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse  # noqa: E402
from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor  # noqa: E402
from liars_poker.infoset import CALL  # noqa: E402
from liars_poker.serialization import load_policy  # noqa: E402
from scripts.run_cfr69_late_resolve_pilot import (  # noqa: E402
    FixedLatePolicy, LateCFRPlus, deal_distribution, root_posterior,
)
from scripts.run_cfr69_late_resolve_vs_j import (  # noqa: E402
    exact_suffix_difference, first_candidate_late_decision,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--j", required=True)
    parser.add_argument("--game", type=int, required=True)
    parser.add_argument("--seat", type=int, choices=(0, 1), required=True)
    parser.add_argument("--seed", type=int, default=604071)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    base_policy, _ = load_policy(args.base)
    j_policy, _ = load_policy(args.j)
    for policy in (base_policy, j_policy):
        policy.device = torch.device(args.device)
        for model in (policy.model_p1, policy.model_p2):
            model.to(policy.device)
        policy.eval()
    base = BatchedLimitedBestResponse(base_policy, depth=1, cache_size=30000,
                                      max_batch_histories=128)
    j = BatchedLimitedBestResponse(j_policy, depth=1, cache_size=30000,
                                   max_batch_histories=128)
    pairs, probabilities = deal_distribution(base.spec, base.hands)
    rng = np.random.default_rng(args.seed)
    for game in range(args.game + 1):
        h0, h1 = map(int, pairs[rng.choice(len(pairs), p=probabilities)])
        records = []
        for seat, hands in ((0, (h0, h1)), (1, (h1, h0))):
            root = first_candidate_late_decision(base, j, hands, seat, rng, 60)
            records.append((hands, root))
    hands, root = records[args.seat]
    if root is None:
        raise ValueError("Requested game/seat has no late resolver decision")
    posterior = root_posterior(base, root)
    reaches = [np.ones(base.n), np.ones(base.n)]
    previous = 0
    for claim in range(base.k):
        if not root & (1 << claim):
            continue
        maker = previous.bit_count() & 1
        policy = base if maker == args.seat else j
        reaches[maker] *= policy._probs(previous)[:, claim + 1]
        previous |= 1 << claim
    prior = np.asarray([adjustment_factor(base.spec, (), hand)
                        for hand in base.hands], dtype=np.float64)
    blockers = np.asarray([[adjustment_factor(base.spec, a, b)
                            for b in base.hands] for a in base.hands])
    actual_joint = prior[:, None] * blockers * reaches[0][:, None] * reaches[1][None, :]
    actual_posterior = actual_joint / actual_joint.sum()
    fixed = FixedLatePolicy(base, root,
                            LateCFRPlus(base, root, posterior).solve(args.iterations))
    delta, baseline, resolved = exact_suffix_difference(base, j, fixed, root,
                                                         hands, args.seat)
    actor = root.bit_count() & 1
    legal = base._actions(root)
    cols = [0 if action == CALL else action + 1 for action in legal]
    original = base._probs(root)[hands[actor], cols]
    modified = fixed.probabilities_for_hid(root)[hands[actor], cols]
    print(json.dumps({
        "game": args.game, "seat": args.seat, "hands": hands, "root": root,
        "root_claims": [claim for claim in range(base.k) if root & (1 << claim)],
        "root_actor": actor, "posterior_pair_probability": float(posterior[hands]),
        "posterior_candidate_hand_mass":
            float(posterior[hands[0]].sum() if args.seat == 0 else posterior[:, hands[1]].sum()),
        "j_pair_probability": float(actual_posterior[hands]),
        "j_candidate_hand_mass":
            float(actual_posterior[hands[0]].sum() if args.seat == 0 else actual_posterior[:, hands[1]].sum()),
        "legal_actions": legal, "snapshot_row": original.tolist(),
        "resolved_row": modified.tolist(), "baseline_tail": baseline,
        "resolved_tail": resolved, "delta": delta,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
