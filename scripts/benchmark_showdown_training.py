"""Bounded full-width 2v2 traversal-batch sweep; not the production run."""
import argparse
import gc
import json
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from liars_poker.training.cfr_plus_69 import make_trainer, experiment_settings
from liars_poker.serialization import save_policy
from scripts.run_cfr_plus_69_sparse_adaptive import main as launcher_main
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    torch.set_num_threads(1)
    with patch.object(sys, "argv", ["runner", "--run-dir", str(a.output.parent / "unused"),
                                    "--config", "configs/neural_cfr_plus/showdown_rank6_2v2.json"]):
        with patch("scripts.run_cfr_plus_69_sparse_adaptive.run") as run:
            launcher_main()
    config = experiment_settings(run.call_args.args[0])
    records = []
    for batch in (8, 32, 128, 512, 1024):
        trainer = make_trainer({**config, "traversal_batch_size": batch})
        for iteration in range(3):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            result = trainer.run_iteration(traversals_per_player=(512, 512))
            torch.cuda.synchronize()
            record = {"batch": batch, "iteration": iteration + 1, "seconds": time.perf_counter() - start,
                      "edges": result["sampled_claim_edges_by_player"],
                      "traversal_s": result["traversal_s_by_player"],
                      "regret_fit_s": result["regret_training_s_by_player"],
                      "strategy_fit_s": result["strategy_training_s_by_player"],
                      "peak_GiB": torch.cuda.max_memory_allocated() / 2**30}
            records.append(record)
            print(json.dumps(record), flush=True)
            a.output.parent.mkdir(parents=True, exist_ok=True)
            a.output.write_text(json.dumps(records, indent=2))
        del trainer
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
