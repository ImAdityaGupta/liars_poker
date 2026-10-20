from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from liars_poker.algo.neural_cfr_plus_gpu import GPUDeepCFRPlusTraverser
from scripts.benchmark_cfr69_call_averaging import load_frozen_trainer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--q-model", type=Path, required=True)
    parser.add_argument("--roots", type=int, default=2)
    args = parser.parse_args()
    if args.roots <= 0:
        parser.error("roots must be positive")
    torch.set_num_threads(2)
    trainer = load_frozen_trainer(args.checkpoint, args.q_model)
    trainer.call_averaging = True
    trainer.call_averaging_opportunities = 2
    trainer.call_averaging_row_cap = 65_536
    trainer.call_averaging_cache_size = 2_048
    traverser = GPUDeepCFRPlusTraverser(trainer)
    result = []
    for player in (0, 1):
        traversal = traverser.run_traversals(
            player, args.roots, profile=True, commit_records=False,
            suffix_repeats=trainer.traverser_suffix_repeats,
        )
        values = traversal["root_values"]
        if not torch.isfinite(values).all():
            raise FloatingPointError(f"Non-finite root values for player {player}")
        result.append({
            "player": player,
            "roots": args.roots,
            "mean_root_value": float(values.mean()),
            "peak_allocated_gib": traversal["peak_allocated_bytes"] / 2**30,
            "cached_histories": len(traverser.call_averaging_cache),
        })
        traverser.clear_call_averaging_cache()
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
