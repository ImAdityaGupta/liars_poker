"""Score an opening policy against its sampled full-game depth-one response."""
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--opening-policy", type=Path,
                       help="Array indexed [P1 hand, opening claim]")
    group.add_argument("--blueprint-base", type=Path,
                       help="Use the loaded blueprint's first-move probabilities")
    args = parser.parse_args()
    raw = np.load(args.table / "raw_values.npy", mmap_mode="r")
    pairs = np.load(args.table / "pairs.npy")
    chance = np.load(args.table / "chance.npy").astype(np.float64)
    if chance.ndim == 2:
        chance = chance[pairs[:, 0], pairs[:, 1]]
    if args.opening_policy:
        opening = np.load(args.opening_policy).astype(np.float64)
    else:
        from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
        from liars_poker.serialization import load_policy
        policy, _ = load_policy(str(args.blueprint_base))
        policy.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        policy.model_p1.to(policy.device)
        opening = np.asarray(BatchedLimitedBestResponse(policy, depth=1)
                             ._probs(0)[:, 1:], dtype=np.float64)
        opening /= opening.sum(axis=1, keepdims=True)
    if raw.shape[2] != len(pairs) or len(chance) != len(pairs):
        raise ValueError("Table pair arrays are inconsistent")
    if opening.shape != (126, raw.shape[0]):
        raise ValueError(f"Opening policy shape {opening.shape} is incompatible")
    if not np.allclose(opening.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("Opening policy rows do not sum to one")
    policy_by_pair = opening[pairs[:, 0], :].T
    scores = np.einsum("crp,cp,p->r", raw, policy_by_pair, chance,
                       optimize=True)
    mean_score = float(scores.mean())
    p2_win = float((1.0 - mean_score) / 2.0)
    discovered = float(p2_win - 0.5)
    if len(scores) > 1:
        se = float(scores.std(ddof=1) / np.sqrt(len(scores)) / 2.0)
        margin = 2.364624251 * se  # Student-t 95% interval, 7 degrees of freedom.
    else:
        se = margin = float("nan")
    result = {
        "replicates": len(scores),
        "p1_expected_payoff": mean_score,
        "p2_win_probability": p2_win,
        "d1_discovered_exploitability": discovered,
        "d1_exploitability_ci95": [discovered - margin, discovered + margin],
        "mc_standard_error": se,
    }
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
