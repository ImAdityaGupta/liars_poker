"""Finish a checkpointed full D1 continuation column with disjoint workers."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_cfr69_nested_table_first import write_json


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--base-table", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--reps", type=int, default=16)
    ap.add_argument("--checkpoint-every", type=int, default=5)
    ap.add_argument("--responder-cache-size", type=int, default=300_000)
    ap.add_argument("--reach-cache-size", type=int, default=200_000)
    ap.add_argument("--later-choice-cache-size", type=int, default=300_000)
    ap.add_argument("--draw-device", choices=("cpu", "cuda"), default="cpu")
    args = ap.parse_args()
    if args.workers < 2:
        ap.error("The parallel runner needs at least two workers")
    table = args.output
    plan_path = table / "parallel_plan.json"
    progress_path = table / "progress.json"
    old = read_json(progress_path)
    if old is None:
        raise FileNotFoundError(progress_path)
    selected = np.load(table / "public_indices.npy")
    values = np.load(table / "values.npy", mmap_mode="r")
    if values.shape != (len(selected), 14160) or int(old["reps"]) != args.reps:
        raise ValueError("Existing full-column shape or replicate count differs")
    if plan_path.exists():
        plan = read_json(plan_path)
        if (plan is None or plan["workers"] != args.workers or
                plan["total_histories"] != len(selected)):
            raise ValueError("Existing parallel plan differs")
    else:
        plan = {"workers": args.workers, "total_histories": len(selected),
                "base_completed": int(old["completed_histories"]),
                "elapsed_before": float(old["elapsed_seconds"]),
                "reps": args.reps, "snapshot": str(args.snapshot)}
        write_json(plan_path, plan)
    base = plan["base_completed"]
    if base >= len(selected):
        raise ValueError("Column already complete")
    del values

    processes = []
    log_files = []
    started = time.perf_counter()
    try:
        for worker in range(args.workers):
            command = [sys.executable, "-u", "scripts/build_cfr69_nested_full_d1_column.py",
                       "--blueprint", str(args.blueprint), "--snapshot", str(args.snapshot),
                       "--base-table", str(args.base_table), "--output", str(table),
                       "--reps", str(args.reps), "--checkpoint-every",
                       str(args.checkpoint_every), "--workers", str(args.workers),
                       "--worker-id", str(worker), "--partition-base", str(base), "--resume",
                       "--responder-cache-size", str(args.responder_cache_size),
                       "--reach-cache-size", str(args.reach_cache_size),
                       "--later-choice-cache-size", str(args.later_choice_cache_size),
                       "--draw-device", args.draw_device]
            log = (table / f"worker_{worker}.log").open("a", encoding="utf-8")
            log_files.append(log)
            processes.append(subprocess.Popen(command, cwd=ROOT, stdout=log,
                                              stderr=subprocess.STDOUT))
        while True:
            docs = [read_json(table / f"worker_{worker}.json") for worker in range(args.workers)]
            done = base + sum(int(doc.get("completed_items", 0)) for doc in docs if doc)
            latest = max((doc for doc in docs if doc),
                         key=lambda doc: doc.get("last_update_utc", ""), default=old)
            progress = {"stage": "full_d1_column", "status": "running",
                        "completed_histories": done, "total_histories": len(selected),
                        "public_index": latest.get("public_index"),
                        "claims": latest.get("claims"), "reps": args.reps,
                        "elapsed_seconds": plan["elapsed_before"] + time.perf_counter() - started,
                        "workers": [{"id": worker, "completed":
                                     int(docs[worker].get("completed_items", 0)) if docs[worker] else 0,
                                     "total": len(range(base + worker, len(selected), args.workers))}
                                    for worker in range(args.workers)]}
            write_json(progress_path, progress)
            statuses = [process.poll() for process in processes]
            if any(status not in (None, 0) for status in statuses):
                progress["status"] = "failed"
                progress["worker_exit_codes"] = statuses
                write_json(progress_path, progress)
                raise RuntimeError(f"Full-D1 worker failed: {statuses}")
            if all(status == 0 for status in statuses):
                if done != len(selected):
                    raise RuntimeError(f"Workers exited but only {done}/{len(selected)} rows saved")
                progress["status"] = "complete"
                write_json(progress_path, progress)
                write_json(table / "metrics.json", {"histories": len(selected),
                           "hand_pairs": 14160, "reps": args.reps,
                           "full_depth_one_after_cut": True,
                           "snapshot": str(args.snapshot),
                           "seconds_wall_parallel": time.perf_counter() - started,
                           "workers": args.workers,
                           "base_completed": base})
                print(json.dumps(progress), flush=True)
                return
            time.sleep(5)
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for log in log_files:
            log.close()


if __name__ == "__main__":
    main()
