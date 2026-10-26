"""Check frozen R7 first-reply choices across batch construction paths."""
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

from scripts.cfr69_nested_handoff import P1PrefixPolicy
from scripts.run_cfr69_online_response_meta import full_d1_reference_engine


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--r7-snapshot", type=Path, required=True)
    ap.add_argument("--history", type=int, nargs=4, required=True)
    args = ap.parse_args()
    root = tuple(args.history)
    prefix = P1PrefixPolicy.from_files(args.r7_snapshot / "opening.npy",
                                        args.r7_snapshot)
    baseline = full_d1_reference_engine(args.blueprint, "cuda", prefix, None, 32)
    optimized = full_d1_reference_engine(args.blueprint, "cuda", prefix, None, 32)
    prep = optimized.prepare_first_responder_choices(root)
    hand_count = len(baseline.hands)
    issues = []
    for claim in range(root[-1] + 1, baseline.n_claims):
        history = torch.zeros((hand_count, baseline.n_claims),
                              device="cuda", dtype=torch.float32)
        history[:, [*root, claim]] = 1
        last = torch.full((hand_count,), claim, device="cuda", dtype=torch.int64)
        hands = torch.arange(hand_count, device="cuda")
        direct = baseline._response_actions(history, last, hands, 5).cpu().numpy()
        lookup = optimized._response_actions(history, last, hands, 5).cpu().numpy()
        wrong = np.flatnonzero(direct != lookup)
        if len(wrong):
            issues.append({"claim": claim, "mismatches": len(wrong),
                           "examples": [[int(h), int(direct[h]), int(lookup[h])]
                                        for h in wrong[:5]]})
    print(json.dumps({"root": root, "prepare_seconds": prep,
                      "issues": issues}, indent=2), flush=True)


if __name__ == "__main__":
    main()
