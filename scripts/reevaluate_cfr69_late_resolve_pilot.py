"""Reevaluate saved late CFR+ policies on common conditional deals and uniforms."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse  # noqa: E402
from liars_poker.serialization import load_policy  # noqa: E402
from scripts.run_cfr69_late_resolve_pilot import (  # noqa: E402
    FixedLatePolicy, paired_evaluation, root_posterior,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--eval-games", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=604069)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(2)
    original = json.loads(args.pilot.read_text(encoding="utf-8"))
    base_hash = hashlib.sha256()
    for name in ("metadata.json", "blobs.npz"):
        base_hash.update((args.policy / name).read_bytes())
    if base_hash.hexdigest() != original["base_policy_sha256"]:
        raise ValueError("Base policy does not match the pilot")
    base, _ = load_policy(str(args.policy))
    base.device = torch.device(args.device)
    for model in (base.model_p1, base.model_p2):
        model.to(base.device)
    base.eval()
    source = BatchedLimitedBestResponse(base, depth=1, cache_size=12000,
                                        max_batch_histories=128)
    result = {
        "pilot": str(args.pilot), "base_policy_sha256": base_hash.hexdigest(),
        "eval_games_per_root_per_seat": args.eval_games,
        "common_draws_across_iteration_budgets": True,
        "roots": [],
    }
    with np.load(args.bundle) as bundle:
        for root_index, record in enumerate(original["roots"]):
            root = int(record["history"])
            posterior = root_posterior(source, root)
            item = {"history": root, "last_claim": record["last_claim"],
                    "acting_seat": record["acting_seat"], "count": record["count"],
                    "budgets": {}}
            for iterations in original["iterations"]:
                strategy = bundle[f"root{root_index}_iter{iterations}"].astype(np.float64)
                fixed = FixedLatePolicy(source, root, strategy)
                item["budgets"][str(iterations)] = paired_evaluation(
                    source, root, posterior, fixed, args.eval_games,
                    args.seed + 1009 * (root_index + 1),
                )
                del fixed
                scores = item["budgets"][str(iterations)]
                print(json.dumps({"root": root_index + 1, "iterations": iterations,
                                  "seat0_delta": scores["0"]["paired_delta"],
                                  "seat1_delta": scores["1"]["paired_delta"]}), flush=True)
            result["roots"].append(item)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
