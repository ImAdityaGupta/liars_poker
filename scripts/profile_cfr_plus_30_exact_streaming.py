from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from liars_poker.algo.br_exact_streaming import StreamingExactBestResponse
from liars_poker.policies.neural import NeuralPolicy
from liars_poker.serialization import load_policy


DEFAULT_POLICY = Path(
    "artifacts/cfr_plus_30_5090_archive/extracted_policies/cfr30_5090_export_20261007/"
    "cfr30_5090_lr1e4_fork_0210_20261006/snapshots/1110m/average_policy"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy-dir", type=Path, default=DEFAULT_POLICY)
    parser.add_argument("--prefix-claims", type=int, nargs="*", default=[20])
    parser.add_argument("--responder-seat", type=int, choices=(0, 1), default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-histories", type=int, default=128)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    policy, spec = load_policy(str(args.policy_dir))
    if not isinstance(policy, NeuralPolicy):
        raise TypeError("Expected an average NeuralPolicy")
    policy.device = torch.device(args.device)
    policy.model_p1.to(policy.device)
    policy.model_p2.to(policy.device)
    solver = StreamingExactBestResponse(policy, batch_histories=args.batch_histories)
    if len(solver.rules.claims) != 30:
        raise ValueError(f"Expected 30 claims, got {len(solver.rules.claims)}")

    reach = np.ones(solver.hand_count, dtype=np.float64)
    prefix = 0
    for depth, claim in enumerate(args.prefix_claims):
        if claim not in solver.rules.legal_actions_from_last(prefix.bit_length() - 1 if prefix else None):
            raise ValueError(f"Illegal prefix claim {claim}")
        if depth % 2 != args.responder_seat:
            probabilities = solver.probabilities(np.asarray([prefix], dtype=np.int64), 1 - args.responder_seat)
            reach *= probabilities[0, :, claim + 1]
        prefix |= 1 << claim

    started = time.perf_counter()
    result = solver.solve_subtree(
        prefix, reach, args.responder_seat,
        max_suffix_claims=solver.claim_count - prefix.bit_length(),
    )
    if policy.device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    report = {
        "policy_dir": str(args.policy_dir),
        "spec": spec.to_json(),
        "prefix_claims": args.prefix_claims,
        "responder_seat": args.responder_seat,
        "histories": result.histories,
        "opponent_queries": result.opponent_queries,
        "elapsed_s": elapsed,
        "histories_per_s": result.histories / elapsed,
        "subtree_win_by_hand": np.divide(
            result.weighted_wins, result.mass,
            out=np.zeros(solver.hand_count), where=result.mass > 0,
        ).tolist(),
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
