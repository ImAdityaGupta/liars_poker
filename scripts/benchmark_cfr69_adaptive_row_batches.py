from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from liars_poker.algo.action_value_baseline import ActionValueFitter
from liars_poker.algo.neural_cfr_plus_gpu import GPUDeepCFRPlusTraverser
from scripts.run_cfr_plus_18_neural_o4_cpu import atomic_json
from scripts.run_cfr_plus_69_sparse_adaptive import install_q, make_trainer


def next_batch_size(current: int, peak_rows: int, target_rows: int, maximum: int) -> int:
    if min(current, peak_rows, target_rows, maximum) <= 0:
        raise ValueError("Batch sizes and row counts must be positive")
    suggested = math.floor(0.8 * target_rows * current / peak_rows)
    return min(maximum, current * 2, max(1, suggested))


def q_limit_for_batch(base_limit: int, base_batch: int, batch: int, reference: int) -> int:
    groups = max(1, math.ceil(batch / reference))
    return max(1, math.ceil(base_limit * batch / base_batch / groups))


def load_checkpoint(source: Path, output: Path):
    config = json.loads((source / "manifest.json").read_text())["settings"]
    trainer = make_trainer(config)
    scratch = output / "source_checkpoint.pt"
    try:
        with gzip.open(source / "latest_checkpoint.pt.gz", "rb") as compressed, scratch.open("wb") as uncompressed:
            shutil.copyfileobj(compressed, uncompressed, length=8 * 1024**2)
        state = torch.load(scratch, map_location="cpu", weights_only=False)
    finally:
        scratch.unlink(missing_ok=True)
    for model, weights in zip(trainer.regret_nets, state["regret_nets"]):
        model.load_state_dict(weights)
    trainer.iteration = state["iteration"] + 1
    fitter = ActionValueFitter(81, 70, hidden_size=256)
    fitter.load_state_dict(state["action_value_fitter"])
    del state
    gc.collect()
    install_q(trainer, fitter, output)
    trainer.action_value_record_reference_batch = config["traversal_batch_size"]
    return trainer


def measure(trainer, roots: tuple[int, int], *, start_batch: int, base_batch: int,
            maximum: int, target_rows: int | None, base_limit: int,
            reference_batch: int, streaming_row_budget: int | None = None):
    for buffer in trainer.regret_buffers:
        buffer.clear()
    for buffer in trainer.strategy_buffers:
        buffer.size = buffer.seen = 0
        buffer.sampler_rng.seed(17)
    trainer._action_value_records = []
    trainer.traversal_streaming = streaming_row_budget is not None
    trainer.traversal_live_row_budget = streaming_row_budget
    torch.manual_seed(50317)
    torch.cuda.manual_seed_all(50317)
    traverser = GPUDeepCFRPlusTraverser(trainer)
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    cases = []
    edges = 0
    for seat, count in enumerate(roots):
        remaining = count
        batch = start_batch
        while remaining:
            size = min(batch, remaining)
            trainer.action_value_record_limit_per_layer = q_limit_for_batch(
                base_limit, base_batch, size, reference_batch,
            )
            result = traverser.run_traversals(seat, size)
            edges += result["sampled_claim_edges"]
            peak_rows = result.get("peak_frontier_rows", size)
            cases.append({
                "seat": seat,
                "batch": size,
                "peak_frontier_rows": peak_rows,
                "total_frontier_rows": result.get("total_frontier_rows"),
                "sampled_claim_edges": result["sampled_claim_edges"],
                "streamed_row_splits": result.get("streamed_row_splits", 0),
            })
            remaining -= size
            if target_rows is not None:
                batch = next_batch_size(size, peak_rows, target_rows, maximum)
    torch.cuda.synchronize()
    measured = {
        "seconds": time.perf_counter() - started,
        "edges": edges,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "q_records": sum(records[0].shape[0] for records in trainer._action_value_records),
        "batches": cases,
    }
    trainer._action_value_records = None
    del traverser
    gc.collect()
    torch.cuda.empty_cache()
    return measured


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--maximum-batch", type=int, default=256)
    parser.add_argument("--target-rows", type=int, nargs="+", default=[50000, 100000, 200000])
    parser.add_argument("--streaming-budgets", type=int, nargs="*", default=[])
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    source = args.root / args.arm
    trainer = load_checkpoint(source, args.output)
    progress = json.loads((source / "summary.json").read_text())
    roots = tuple(progress["edge_controller"]["last_roots"])
    base_batch = json.loads((args.root / "traversal_batches.json").read_text())[args.arm]
    base_limit = json.loads((args.root / "q_record_limits.json").read_text())[args.arm]
    reference_batch = trainer.action_value_record_reference_batch
    report = {"arm": args.arm, "iteration": trainer.iteration, "roots": roots,
              "base_batch": base_batch, "base_q_limit": base_limit, "cases": []}
    cases = [("warmup", None, base_batch, None), ("fixed", None, base_batch, None)]
    cases.extend((f"adaptive_{value}", value, base_batch, None) for value in args.target_rows)
    cases.append(("fixed_max", None, args.maximum_batch, None))
    cases.extend((f"streaming_{value}", None, args.maximum_batch, value)
                 for value in args.streaming_budgets)
    cases.append(("fixed_repeat", None, base_batch, None))
    for label, target, start_batch, streaming_budget in cases:
        print(f"[case] {label}", flush=True)
        try:
            result = measure(trainer, roots, start_batch=start_batch, base_batch=base_batch,
                             maximum=args.maximum_batch, target_rows=target,
                             base_limit=base_limit, reference_batch=reference_batch,
                             streaming_row_budget=streaming_budget)
            if label != "warmup":
                report["cases"].append({"label": label, "status": "complete", **result})
        except RuntimeError as error:
            report["cases"].append({"label": label, "status": "failed", "error": str(error)})
            trainer._action_value_records = None
            torch.cuda.empty_cache()
        atomic_json(args.output / "results.json", report)


if __name__ == "__main__":
    main()
