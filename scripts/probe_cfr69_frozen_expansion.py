from __future__ import annotations

import argparse
from collections import deque
import gc
import hashlib
import json
import math
from pathlib import Path
from statistics import median, mean, stdev
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from liars_poker.algo.action_value_baseline import ActionValueFitter
from liars_poker.algo.neural_cfr_plus_gpu import GPUDeepCFRPlusTraverser
from scripts.run_cfr_plus_69_sparse_adaptive import install_q, make_trainer


SCHEDULES = {"E20": (69, 20, 10, 2), "E43": (69, 4, 3)}


def digest(models):
    checksum = hashlib.sha256()
    for model in models:
        for name, tensor in model.state_dict().items():
            checksum.update(name.encode())
            checksum.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return checksum.hexdigest()


def buffer_audit(parent):
    report = {}
    for arm in ("L1", "L3", "L10", "E42", "E82", "E43", "E20"):
        run = parent / ("cfr69_lr_screen_20261013" if arm.startswith("L")
                        else "cfr69_edge_allocation_20261014") / arm
        config = json.loads((run / "manifest.json").read_text())["settings"]
        recent = deque(maxlen=100)
        maximum = [0, 0]
        mismatch = 0
        with (run / "training.jsonl").open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    continue
                row = json.loads(line)
                sizes = row["regret_buffer_sizes"]
                maximum = [max(old, size) for old, size in zip(maximum, sizes)]
                mismatch += sizes != row["regret_records"]
                if row["iteration"] > 100:
                    recent.append(row)
        seats = []
        for seat in (0, 1):
            count = median(row["regret_buffer_sizes"][seat] for row in recent)
            draws = config["regret_train_steps"] * min(config["regret_batch_size"], count)
            seats.append({"median_rows": count, "row_draws_per_update": draws,
                          "expected_row_fraction_drawn": 1 - (1 - 1 / count) ** draws,
                          "median_visited_infosets": median(row["regret_fit_metrics"][seat]["visited_infosets"]
                                                             for row in recent)})
        report[arm] = {"capacity_per_player": config["regret_buffer_capacity"],
                       "maximum_buffer_rows": maximum, "record_size_mismatches": mismatch,
                       "latest_100": seats}
    return report


def probe(trainer, output, replicates=8):
    traverser = GPUDeepCFRPlusTraverser(trainer)
    original_deals = traverser._sample_deals
    rows = []
    for replicate in range(replicates):
        for seat in (0, 1):
            for block in range(1 if seat == 0 else 4):
                seed = 73000 + 100 * replicate + 10 * seat + block
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                deals = original_deals(128)
                traverser._sample_deals = lambda count: deals
                for arm in (list(SCHEDULES) if replicate % 2 == 0 else list(reversed(SCHEDULES))):
                    traverser.action_sample_schedule = SCHEDULES[arm]
                    torch.manual_seed(seed + 100000)
                    torch.cuda.manual_seed_all(seed + 100000)
                    start = time.perf_counter()
                    with torch.inference_mode():
                        stats = traverser.run_traversals(seat, 128, commit_records=False)
                    torch.cuda.synchronize()
                    rows.append({"replicate": replicate, "player": seat + 1, "block": block,
                                 "arm": arm, "roots": 128, "sampled_edges": stats["sampled_claim_edges"],
                                 "regret_rows": stats["regret_records"], "wall_s": time.perf_counter() - start})
        print(f"Completed matched replicate {replicate + 1}/{replicates}", flush=True)
    grouped = {}
    for arm in SCHEDULES:
        selected = [row for row in rows if row["arm"] == arm]
        grouped[arm] = {"edges_per_root": sum(row["sampled_edges"] for row in selected) / sum(row["roots"] for row in selected),
                        "by_player": {str(seat): sum(row["sampled_edges"] for row in selected if row["player"] == seat)
                                      / sum(row["roots"] for row in selected if row["player"] == seat)
                                      for seat in (1, 2)}}
    differences = []
    ratios = []
    for replicate in range(replicates):
        totals = {arm: sum(row["sampled_edges"] for row in rows
                           if row["replicate"] == replicate and row["arm"] == arm) / 640 for arm in SCHEDULES}
        differences.append(totals["E43"] - totals["E20"])
        ratios.append(totals["E43"] / totals["E20"])
    if replicates != 8:
        raise ValueError("This probe uses eight replicates and a Student-t interval with seven degrees of freedom")
    half = 2.3646242510102993 * stdev(differences) / math.sqrt(replicates)
    return {"cases": grouped, "paired_difference_E43_minus_E20": {
        "mean": mean(differences), "low": mean(differences) - half, "high": mean(differences) + half},
        "mean_paired_ratio": mean(ratios), "raw_rows": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    started = time.perf_counter()
    config = json.loads((args.source / "manifest.json").read_text())["settings"]
    config.update(regret_buffer_capacity=4096, strategy_buffer_capacity=4096,
                  traversal_batch_size=128, regret_train_steps=0, strategy_train_steps=0)
    trainer = make_trainer(config)
    state = torch.load(args.source / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
    progress = state["experiment_progress"]
    trainer.iteration = state["iteration"]
    for model, weights in zip(trainer.regret_nets, state["regret_nets"]):
        model.load_state_dict(weights)
    q_state = state["action_value_fitter"]
    fitter = ActionValueFitter(q_state["model"]["0.weight"].shape[1], 70, hidden_size=q_state["hidden_size"])
    fitter.load_state_dict(q_state)
    del state
    gc.collect()
    install_q(trainer, fitter, args.output)
    models = [*trainer.regret_nets, fitter.model]
    before = digest(models)
    trainer._action_value_records = None
    result = probe(trainer, args.output)
    if digest(models) != before or any(buffer.size for buffer in (*trainer.regret_buffers, *trainer.strategy_buffers)):
        raise RuntimeError("Frozen probe mutated model weights or replay")
    result.update(source=str(args.source), source_iteration=trainer.iteration,
                  source_training_min=progress["measured_training_s"] / 60,
                  model_sha256=before, models_unchanged=True, records_committed=False,
                  q_ready=fitter.ready, replicates=8, roots_per_replicate_by_player=[128, 512],
                  traversal_batch=128, wall_s=time.perf_counter() - started,
                  buffer_audit=buffer_audit(args.source.parent.parent))
    (args.output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key not in {"raw_rows", "buffer_audit"}}, indent=2), flush=True)


if __name__ == "__main__":
    main()
