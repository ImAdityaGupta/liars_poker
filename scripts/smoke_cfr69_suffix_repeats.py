"""Read-only 69-claim smoke test for eight selected claims with two suffixes."""

import argparse
import json
from pathlib import Path
import time

import torch

from audit_cfr69_regret_fit import load_source
from liars_poker.algo.neural_cfr_plus_gpu import GPUDeepCFRPlusTraverser


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--roots", type=int, default=8)
    args = parser.parse_args()
    if args.roots <= 0:
        parser.error("--roots must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    trainer, _, _, metadata = load_source(args.source, args.output)
    trainer.traverser_action_sample_schedule = (8,)
    trainer.traverser_action_sample_fraction = None
    trainer.traverser_action_full_first = False
    trainer._action_value_records = None
    trainer._gpu_traverser = GPUDeepCFRPlusTraverser(trainer)
    results = []
    for player in (0, 1):
        for repeats in (1, 2):
            trainer.regret_buffers[player].clear()
            torch.manual_seed(1103 + player)
            torch.cuda.manual_seed_all(1103 + player)
            trainer.rng.seed(1103 + player)
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            result = trainer._gpu_traverser.run_traversals(
                player, args.roots, profile=True, commit_records=True,
                suffix_repeats=repeats,
            )
            torch.cuda.synchronize()
            buffer = trainer.regret_buffers[player]
            if buffer.size <= 0 or not torch.isfinite(
                buffer.targets[:buffer.size]
            ).all():
                raise RuntimeError("Regret rows were empty or nonfinite")
            summary = {
                "player": player,
                "roots": args.roots,
                "suffix_repeats": repeats,
                "seconds": time.perf_counter() - started,
                "sampled_claim_edges": result["sampled_claim_edges"],
                "regret_records": result["regret_records"],
                "strategy_records": result["strategy_records"],
                "peak_frontier_rows": result["peak_frontier_rows"],
                "peak_allocated_bytes": result["peak_allocated_bytes"],
            }
            results.append(summary)
            print(json.dumps(summary), flush=True)
    (args.output / "summary.json").write_text(
        json.dumps({"source": metadata, "results": results}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
