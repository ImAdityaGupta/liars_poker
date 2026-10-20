from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.calibrate_cfr69_allocation import ARMS as SCHEDULES
from scripts.run_cfr_plus_18_neural_o4_cpu import atomic_json, utc

ARMS = {f"{arm}_{label}": {"schedule": list(schedule), "lr": rate}
        for arm, schedule in SCHEDULES.items()
        for label, rate in (("L1", 1e-4), ("L3", 3e-4))}


def oom_recovery_ceilings(current, previous=None):
    previous = current if previous is None else previous
    if len(current) != 2 or len(previous) != 2 or min(current + previous) <= 0:
        raise ValueError("Need two positive player batch sizes")
    return [max(1, min(size, prior) // 2) for size, prior in zip(current, previous)]


def next_block_target(start_iteration, current_iteration, block_iterations):
    if current_iteration < start_iteration:
        raise ValueError("Current iteration precedes arm start")
    return start_iteration + ((current_iteration - start_iteration) // block_iterations + 1) * block_iterations


def child_command(root, arm, target, initial_roots, edge_target, smoke=False, batch_override=None,
                  q_record_limit_override=None, recipes=None, snapshot_iterations=500):
    recipe = (recipes or ARMS)[arm]
    command = [sys.executable, "-u", str(ROOT / "scripts/run_cfr_plus_69_sparse_adaptive.py"),
               "--run-dir", str(root / arm),
               "--k-start", str(initial_roots), "--k-end", str(initial_roots),
               "--edge-target", str(edge_target), "--edge-max-k", "131070",
               "--edge-record-fraction", "0.8", "--snapshot-iterations", str(snapshot_iterations),
               "--compressed-checkpoint", "--regret-lr-mode", "fixed",
               "--regret-fixed-lr", str(recipe["lr"]), "--traversal-batch-size", "128",
               "--max-iterations", str(target)]
    if recipe.get("fraction") is not None:
        command.extend(["--action-fraction", str(recipe["fraction"]), "--action-min-claims", "2"])
    else:
        command.extend(["--action-schedule", *map(str, recipe["schedule"])])
    if recipe.get("steps", 24) != 24:
        command.extend(["--regret-train-steps", str(recipe["steps"])])
    if recipe.get("regret_batch_size", 4096) != 4096:
        command.extend(["--regret-batch-size", str(recipe["regret_batch_size"])])
    if recipe.get("strategy_steps", 6) != 6:
        command.extend(["--strategy-train-steps", str(recipe["strategy_steps"])])
    if recipe.get("regret_record_weighting"):
        command.extend(["--regret-record-weighting", recipe["regret_record_weighting"]])
    if recipe.get("checkpoint_format") == "zstd":
        command.extend(["--checkpoint-format", "zstd"])
    if smoke:
        command.extend(["--smoke", "--o4-steps", "2", "--o4-batch", "32"])
    if batch_override is not None:
        command.extend(["--traversal-batch-override", str(batch_override)])
    if q_record_limit_override is not None:
        command.extend(["--q-record-limit-override", str(q_record_limit_override)])
    if recipe.get("adaptive_batch"):
        command.append("--adaptive-traversal-batch")
    if recipe.get("first_snapshot_iteration"):
        command.extend(["--first-snapshot-iteration", str(recipe["first_snapshot_iteration"])])
    if recipe.get("q_priority_count"):
        command.extend(["--q-priority-count", str(recipe["q_priority_count"])])
    if recipe.get("q_fit_iterations"):
        command.extend(["--q-fit-iterations", str(recipe["q_fit_iterations"])])
    if recipe.get("suffix_repeats", 1) != 1:
        command.extend(["--suffix-repeats", str(recipe["suffix_repeats"])])
    if recipe.get("call_averaging_opportunities"):
        command.extend([
            "--call-averaging-opportunities", str(recipe["call_averaging_opportunities"]),
            "--call-averaging-row-cap", str(recipe.get("call_averaging_row_cap", 65_536)),
            "--call-averaging-cache-size", str(recipe.get("call_averaging_cache_size", 0)),
        ])
    if recipe.get("fork_from"):
        command.extend(["--fork-from", str(recipe["fork_from"])])
    return command


def run(args):
    args.root.mkdir(parents=True, exist_ok=True)
    all_recipes = json.loads(args.recipes.read_text()) if args.recipes else ARMS
    recipes = all_recipes
    if args.arm:
        recipes = {arm: recipes[arm] for arm in args.arm}
    calibration = json.loads(args.calibration.read_text()) if args.calibration else {"rows": []}
    breadth = {}
    for arm in SCHEDULES if not args.recipes else recipes:
        calibration_arm = recipes[arm].get("calibration_arm", arm)
        rows = [row for row in calibration["rows"] if row["arm"] == calibration_arm and row["status"] == "complete"]
        if not rows:
            continue
        largest = max(row["roots_total"] for row in rows)
        values = [row["edges_per_root"] for row in rows if row["roots_total"] == largest]
        breadth[arm] = sum(values) / len(values)
    stop = [False]
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))
    environment = os.environ.copy()
    environment["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    state_path = args.root / "screen_status.json"
    round_index = 1
    snapshot_iterations = args.snapshot_iterations or args.block_iterations
    first_targets = {}
    if args.resume_each_arm:
        for arm, recipe in recipes.items():
            start_iteration = recipe.get("start_iteration", args.start_iteration)
            summary_path = args.root / arm / "summary.json"
            summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
            current_iteration = summary.get("iteration", start_iteration)
            first_targets[arm] = next_block_target(
                start_iteration, current_iteration,
                recipe.get("block_iterations", args.block_iterations),
            )
    while not stop[0] and not (args.root / "PAUSE").exists() and (args.max_rounds is None or round_index <= args.max_rounds):
        for arm, recipe in recipes.items():
            block_iterations = recipe.get("block_iterations", args.block_iterations)
            edge_target = recipe.get("edge_target", args.edge_target)
            snapshot_iterations = recipe.get("snapshot_iterations", args.snapshot_iterations or block_iterations)
            target = (first_targets[arm] + (round_index - 1) * block_iterations
                      if args.resume_each_arm else args.start_iteration + round_index * block_iterations)
            directory = args.root / arm
            directory.mkdir(exist_ok=True)
            ready = directory / "snapshots" / f"{target:08d}i" / "READY.json"
            summary_path = directory / "summary.json"
            summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
            if ready.exists() and summary.get("iteration", 0) >= target:
                continue
            if stop[0] or (args.root / "PAUSE").exists():
                break
            measured_breadth = breadth.get(arm, breadth.get(arm.split("_")[0]))
            initial = max(5, round(edge_target / measured_breadth / 5) * 5) if measured_breadth else recipe.get("initial_roots", 5)
            atomic_json(state_path, {"status": "running", "active_arm": arm,
                        "block_target_iteration": target, "edge_target": edge_target,
                        "block_iterations": block_iterations,
                        "snapshot_iterations": snapshot_iterations,
                        "arms": all_recipes, "updated_utc": utc()})
            batch_path = args.root / 'traversal_batches.json'
            batches = json.loads(batch_path.read_text()) if batch_path.exists() else {}
            q_limit_path = args.root / 'q_record_limits.json'
            q_limits = json.loads(q_limit_path.read_text()) if q_limit_path.exists() else {}
            attempts = 0
            while True:
                log_path = directory / "train.log"
                offset = log_path.stat().st_size if log_path.exists() else 0
                with log_path.open("a") as log:
                    child = subprocess.Popen(child_command(args.root, arm, target, initial, edge_target,
                                                          batch_override=batches.get(arm, batches.get(arm.split('_')[0], recipe.get('microbatch'))),
                                                          q_record_limit_override=q_limits.get(arm),
                                                          recipes=recipes,
                                                          snapshot_iterations=snapshot_iterations),
                                             cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT)
                    while child.poll() is None:
                        if stop[0] or (args.root / "PAUSE").exists():
                            child.terminate()
                            child.wait()
                            break
                        time.sleep(3)
                if not child.returncode or stop[0] or (args.root / "PAUSE").exists():
                    break
                with log_path.open("rb") as log:
                    log.seek(offset)
                    failed_output = log.read().lower()
                if not recipe.get("adaptive_batch") or b"out of memory" not in failed_output or attempts >= 2:
                    break
                attempts += 1
                latest = json.loads(summary_path.read_text()) if summary_path.exists() else {}
                state = latest.get("traversal_batch_controller", {})
                current = state.get("batches", [batches.get(arm, recipe.get("microbatch", 128))] * 2)
                recovery = directory / "batch_recovery.json"
                previous = json.loads(recovery.read_text()) if recovery.exists() else {}
                ceilings = oom_recovery_ceilings(current, previous.get("ceilings"))
                atomic_json(recovery, {"ceilings": ceilings, "oom_retries": attempts,
                                       "updated_utc": utc()})
                atomic_json(state_path, {"status": "oom_retry", "active_arm": arm,
                                         "ceilings": ceilings, "updated_utc": utc()})
            if stop[0] or (args.root / "PAUSE").exists():
                break
            if child.returncode or not ready.exists():
                raise RuntimeError(f"{arm} failed before completing iteration {target}; see {directory / 'train.log'}")
        round_index += 1
    status = "complete" if args.max_rounds is not None and round_index > args.max_rounds else "paused"
    atomic_json(state_path, {"status": status, "active_arm": None, "arms": all_recipes, "updated_utc": utc()})


def main():
    parser = argparse.ArgumentParser(description="Round-robin CFR+ allocation screen")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--recipes", type=Path)
    parser.add_argument("--arm", action="append", help="Run only this arm; repeat to set order")
    parser.add_argument("--edge-target", type=int, default=200000)
    parser.add_argument("--start-iteration", type=int, default=0,
                        help="Iteration reached by all arms before this queue starts")
    parser.add_argument("--block-iterations", type=int, default=500,
                        help="Iterations added per arm before rotating")
    parser.add_argument("--snapshot-iterations", type=int, default=None,
                        help="Policy/checkpoint snapshot cadence; defaults to the block size")
    parser.add_argument("--max-rounds", type=int)
    parser.add_argument("--resume-each-arm", action="store_true",
                        help="Advance each arm one block beyond its current iteration when restarting a rotation")
    args = parser.parse_args()
    if args.edge_target <= 0:
        parser.error("Edge target must be positive")
    snapshot_iterations = args.snapshot_iterations or args.block_iterations
    if args.start_iteration < 0 or args.block_iterations <= 0 or snapshot_iterations <= 0:
        parser.error("Iteration and snapshot cadences must be positive")
    if args.start_iteration % snapshot_iterations or args.block_iterations % snapshot_iterations:
        parser.error("Start, block, and snapshot cadences must align")
    if args.max_rounds is not None and args.max_rounds <= 0:
        parser.error("Max rounds must be positive")
    if not args.recipes and not args.calibration:
        parser.error("Provide recipes or a calibration")
    try:
        run(args)
    except Exception as error:
        atomic_json(args.root / "screen_status.json", {"status": "failed", "error": str(error), "updated_utc": utc()})
        raise


if __name__ == "__main__":
    main()
