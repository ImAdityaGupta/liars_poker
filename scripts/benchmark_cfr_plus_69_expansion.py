from __future__ import annotations

import argparse
import copy
import gc
import json
import signal
import time
import traceback
from pathlib import Path

import torch

from liars_poker.algo.action_value_baseline import ActionValueFitter
from scripts.run_cfr_plus_69_sparse_adaptive import install_q, make_trainer


SCHEDULES = {
    "historical_full_2": (69, 2),
    "E42": (69, 4, 2),
    "E82": (69, 8, 2),
    "E43": (69, 4, 3),
    "wide_20_10_2": (69, 20, 10, 2),
}


def fixed_roots(nominal: int) -> tuple[int, int]:
    return (max(64, round(0.6 * nominal / 64) * 64),
            max(64, round(2.4 * nominal / 64) * 64))


def effective_schedule(schedule, count=6):
    return ["full"] + [schedule[min(decision, len(schedule) - 1)]
                       for decision in range(1, count)]


def main():
    parser = argparse.ArgumentParser(description="Bounded expansion timing; source runs are read-only")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workload", choices=("initial", "late"), required=True)
    parser.add_argument("--budget-seconds", type=float, default=240)
    parser.add_argument("--case-seconds", type=int, default=40)
    parser.add_argument("--nominal-roots", type=int, nargs="+", default=[256, 2048, 4096, 8192])
    parser.add_argument("--arms", nargs="+", choices=tuple(SCHEDULES), default=list(SCHEDULES))
    parser.add_argument("--traversal-batch-size", type=int, default=1024)
    args = parser.parse_args()
    if args.budget_seconds <= 0 or args.case_seconds <= 0 or min(args.nominal_roots) <= 0:
        parser.error("Budgets and roots must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    config = json.loads((args.source / "manifest.json").read_text())["settings"]
    config["traversal_batch_size"] = args.traversal_batch_size
    trainer = make_trainer(config)
    source_iteration = 0
    if args.workload == "late":
        state = torch.load(args.source / "latest_checkpoint.pt", map_location="cpu", weights_only=False)
        source_iteration = state["iteration"]
        for models, key in ((trainer.regret_nets, "regret_nets"),
                            (trainer.strategy_nets, "strategy_nets")):
            for model, weights in zip(models, state[key]):
                model.load_state_dict(weights)
        q_state = state["action_value_fitter"]
        q_input_dim = q_state["model"]["0.weight"].shape[1]
        fitter = ActionValueFitter(q_input_dim, 70, hidden_size=q_state["hidden_size"])
        fitter.load_state_dict(q_state)
        del state
        gc.collect()
        install_q(trainer, fitter, args.output)
    base_weights = [[copy.deepcopy(model.state_dict()) for model in models]
                    for models in (trainer.regret_nets, trainer.strategy_nets)]
    trainer.traverser_action_sample_schedule = SCHEDULES["historical_full_2"]
    trainer._action_value_records = []
    trainer.run_iteration(traversals_per_player=(4, 16))
    torch.cuda.synchronize()
    trainer._action_value_records = None
    results = []
    started = time.perf_counter()

    def expired(_signum, _frame):
        raise TimeoutError("Expansion measurement exceeded its time budget")

    signal.signal(signal.SIGALRM, expired)
    for nominal in args.nominal_roots:
        for arm in args.arms:
            schedule = SCHEDULES[arm]
            if time.perf_counter() - started >= args.budget_seconds:
                break
            counts = fixed_roots(nominal)
            prior = next((row for row in reversed(results)
                          if row["arm"] == arm and row["status"] == "complete"), None)
            if prior and any(count * rows / old > 6_400_000
                             for count, rows, old in zip(counts, prior["regret_records"], prior["roots"])):
                results.append({"arm": arm, "nominal_k": nominal, "roots": counts,
                                "status": "skipped_buffer_projection"})
                continue
            if any(row["arm"] == arm and row["status"] in ("timeout", "out_of_memory") for row in results):
                continue
            for models, weights in zip((trainer.regret_nets, trainer.strategy_nets), base_weights):
                for model, saved in zip(models, weights):
                    model.load_state_dict(saved)
            for optimizer in (*trainer.regret_optimizers, *trainer.strategy_optimizers):
                optimizer.state.clear()
                for group in optimizer.param_groups:
                    group["lr"] = 1e-4
            for buffer in trainer.regret_buffers:
                buffer.clear()
            for buffer in trainer.strategy_buffers:
                buffer.size = 0
                buffer.seen = 0
                buffer.sampler_rng.seed(117)
            trainer.iteration = source_iteration
            trainer.traverser_action_sample_schedule = schedule
            trainer._gpu_traverser = None
            trainer.action_value_record_limit_per_layer = config["q_record_limit_per_layer"]
            torch.manual_seed(117)
            torch.cuda.manual_seed_all(117)
            trainer.rng.seed(117)
            trainer._action_value_records = []
            signal.alarm(min(args.case_seconds, max(1, int(args.budget_seconds - (time.perf_counter() - started)))))
            before = time.perf_counter()
            row = {"arm": arm, "workload": args.workload, "nominal_k": nominal,
                   "roots": counts, "effective_schedule": effective_schedule(schedule),
                   "traversal_batch_size": args.traversal_batch_size}
            print(json.dumps({"event": "start", **row}), flush=True)
            try:
                torch.cuda.reset_peak_memory_stats()
                result = trainer.run_iteration(traversals_per_player=counts)
                torch.cuda.synchronize()
                row.update({"status": "complete", "wall_s": time.perf_counter() - before,
                            "timing": result["timing"],
                            "regret_records": result["new_regret_records"],
                            "strategy_records": result["new_strategy_records"],
                            "action_sampling": result["action_sampling"],
                            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
                            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
                            "q_record_blocks": len(trainer._action_value_records),
                            "traversal_us_per_root": result["timing"]["traversal_s"] * 1e6 / sum(counts)})
            except TimeoutError as error:
                row.update(status="timeout", error=str(error), wall_s=time.perf_counter() - before)
            except torch.cuda.OutOfMemoryError as error:
                row.update(status="out_of_memory", error=str(error),
                           failure_stack=traceback.format_exc(), wall_s=time.perf_counter() - before)
            except RuntimeError as error:
                if "capacity" not in str(error).lower() and "overwrite" not in str(error).lower():
                    raise
                row.update(status="buffer_limit", error=str(error), wall_s=time.perf_counter() - before)
            finally:
                signal.alarm(0)
                trainer._action_value_records = None
                trainer._gpu_traverser = None
                gc.collect()
                torch.cuda.empty_cache()
            results.append(row)
            print(json.dumps(row), flush=True)
            (args.output / f"{args.workload}.json").write_text(json.dumps({
                "workload": args.workload, "source_iteration": source_iteration,
                "elapsed_s": time.perf_counter() - started, "results": results,
                "note": "Short independent timing iterations, not learning runs; fresh optimizers and reservoirs. Q fitting and O4 excluded."
            }, indent=2))
        if time.perf_counter() - started >= args.budget_seconds:
            break
    (args.output / f"{args.workload}.json").write_text(json.dumps({
        "workload": args.workload, "source_iteration": source_iteration,
        "elapsed_s": time.perf_counter() - started, "results": results,
        "note": "Short independent timing iterations, not learning runs; fresh optimizers and reservoirs. Q fitting and O4 excluded."
    }, indent=2))


if __name__ == "__main__":
    main()
