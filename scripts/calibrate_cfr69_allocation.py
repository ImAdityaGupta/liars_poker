from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from liars_poker.algo.neural_cfr_plus_gpu import GPUDeepCFRPlusTraverser
from scripts.run_cfr_plus_18_neural_o4_cpu import atomic_json
from scripts.run_cfr_plus_69_sparse_adaptive import make_trainer


ARMS = {"A2": (69, 2), "A4": (69, 4, 2), "A8": (69, 8, 2),
        "B4": (69, 4, 4), "B84": (69, 8, 4), "B8": (69, 8, 8),
        "C12": (69, 12, 6, 2), "C20": (69, 20, 10, 2), "C30": (69, 30, 15, 2)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    config = json.loads(args.source_manifest.read_text())["settings"]
    config.update(regret_buffer_capacity=500000, strategy_buffer_capacity=500000,
                  regret_train_steps=24, strategy_train_steps=6, traversal_batch_size=128)
    trainer = make_trainer(config)
    trainer.iteration = 1
    trainer._action_value_records = None
    weights = [[copy.deepcopy(model.state_dict()) for model in models]
               for models in (trainer.regret_nets, trainer.strategy_nets)]
    report = {"status": "running", "arms": ARMS, "rows": [], "initial_seed": config["seed"],
              "regret_steps": 24, "strategy_steps": 6, "regret_lr": 1e-4, "strategy_lr": 1e-3,
              "q_ready": False, "case_count": 81, "case": 0,
              "description": "Frozen fresh policies; fitting costs measured on temporary copies, then discarded."}
    path = args.output / "calibration.json"
    atomic_json(path, report)
    started = time.perf_counter()

    def timeout(*_):
        raise TimeoutError("Calibration case exceeded 20 seconds")
    signal.signal(signal.SIGALRM, timeout)
    for multiplier in (1, 4, 16):
        for replicate in range(3):
            for arm, schedule in ARMS.items():
                if time.perf_counter() - started > 240:
                    report["status"] = "budget_reached"
                    atomic_json(path, report)
                    return
                report.update(active_arm=arm, case=report["case"] + 1)
                atomic_json(path, report)
                for models, saved in zip((trainer.regret_nets, trainer.strategy_nets), weights):
                    for model, state in zip(models, saved):
                        model.load_state_dict(state)
                for optimizer in (*trainer.regret_optimizers, *trainer.strategy_optimizers):
                    optimizer.state.clear()
                    for group in optimizer.param_groups:
                        group["lr"] = 1e-4 if any(optimizer is candidate for candidate in trainer.regret_optimizers) else 1e-3
                for buffer in trainer.regret_buffers:
                    buffer.clear()
                for buffer in trainer.strategy_buffers:
                    buffer.size = buffer.seen = 0
                    buffer.sampler_rng.seed(17)
                trainer.traverser_action_sample_schedule = schedule
                traverser = GPUDeepCFRPlusTraverser(trainer)
                row = {"arm": arm, "replicate": replicate, "roots_by_player": [multiplier, 4 * multiplier],
                       "roots_total": 5 * multiplier, "schedule": schedule, "status": "complete",
                       "timing_warmup": report["case"] == 1}
                signal.alarm(20)
                try:
                    torch.cuda.reset_peak_memory_stats()
                    edges = []
                    visits = []
                    traversal_s = 0.0
                    original_deals = traverser._sample_deals
                    for seat, count in enumerate(row["roots_by_player"]):
                        seed = 50000 + 100 * replicate + seat
                        torch.manual_seed(seed)
                        torch.cuda.manual_seed_all(seed)
                        deals = original_deals(count)
                        traverser._sample_deals = lambda size: deals
                        torch.manual_seed(seed + 1000)
                        torch.cuda.manual_seed_all(seed + 1000)
                        torch.cuda.synchronize()
                        begin = time.perf_counter()
                        with torch.inference_mode():
                            stats = traverser.run_traversals(seat, count)
                        torch.cuda.synchronize()
                        traversal_s += time.perf_counter() - begin
                        edges.append(stats["sampled_claim_edges"])
                        visits.append(stats["regret_records"])
                    torch.cuda.synchronize()
                    begin = time.perf_counter()
                    for seat, count in enumerate(row["roots_by_player"]):
                        trainer._train_regret(seat, count)
                    for seat in (0, 1):
                        trainer._train_strategy(seat)
                    torch.cuda.synchronize()
                    fitting_s = time.perf_counter() - begin
                    row.update(edges_by_player=edges, edges=sum(edges), edges_per_root=sum(edges) / row["roots_total"],
                               regret_rows_by_player=visits, traversal_s=traversal_s, fitting_s=fitting_s,
                               cost_ratio=traversal_s / fitting_s,
                               peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3)
                except (TimeoutError, RuntimeError, OverflowError) as error:
                    row.update(status="failed", error=str(error))
                    torch.cuda.empty_cache()
                finally:
                    signal.alarm(0)
                report["rows"].append(row)
                report["wall_s"] = time.perf_counter() - started
                atomic_json(path, report)
                print(json.dumps(row), flush=True)
    report.update(status="complete", active_arm=None, wall_s=time.perf_counter() - started)
    atomic_json(path, report)


if __name__ == "__main__":
    main()
