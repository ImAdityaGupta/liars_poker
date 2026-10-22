"""Resume the range-mix LP panel with independent roots solved in parallel."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{Path(str(time.time_ns())).name}.tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(path)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--first-source", type=Path, required=True)
    p.add_argument("--second-source", type=Path, required=True)
    p.add_argument("--first-policy", type=Path, required=True)
    p.add_argument("--second-policy", type=Path, required=True)
    p.add_argument("--mix-b", type=float, default=0.5)
    p.add_argument("--start-index", type=int, default=11)
    p.add_argument("--end-index", type=int, default=200)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--solver-method", choices=("highs", "highs-ds", "highs-ipm"),
                   default="highs")
    p.add_argument("--solve-only", action="store_true",
                   help="Do not enter the full-panel evaluation stage after solving this slice")
    a = p.parse_args()
    if a.workers < 1 or a.start_index < 0 or a.start_index >= a.end_index or a.end_index > 200:
        p.error("require workers > 0 and 0 <= start-index < end-index <= 200")

    runner = Path(__file__).with_name("run_cfr69_range_mix_guarded_lp.py")
    common = [sys.executable, "-u", str(runner), "--out", str(a.out),
              "--first-source", str(a.first_source), "--second-source", str(a.second_source),
              "--first-policy", str(a.first_policy), "--second-policy", str(a.second_policy),
              "--mix-b", str(a.mix_b), "--skip-evaluation",
              "--solver-method", a.solver_method]
    count = a.end_index - a.start_index
    chunks = [(a.start_index + i * count // a.workers,
               a.start_index + (i + 1) * count // a.workers)
              for i in range(a.workers)]
    procs = []
    for wid, (start, end) in enumerate(chunks):
        if start >= end:
            continue
        log = (a.out / "parallel_logs" / f"worker_{wid:02d}.log")
        log.parent.mkdir(parents=True, exist_ok=True)
        stream = log.open("w", encoding="utf-8")
        cmd = common + ["--start-index", str(start), "--end-index", str(end),
                        "--worker-mode", "--worker-id", str(wid)]
        procs.append((wid, start, end, subprocess.Popen(cmd, stdout=stream,
                                                        stderr=subprocess.STDOUT), stream))
    write_json(a.out / "status.json", {"stage": "solving_parallel", "completed": a.start_index,
                                       "total": 200, "updated_utc": datetime.now(timezone.utc).isoformat(),
                                       "workers": a.workers})

    while any(proc.poll() is None for _, _, _, proc, _ in procs):
        done = 0
        current = None
        for wid, start, end, proc, _ in procs:
            status_path = a.out / "worker_status" / f"worker_{wid:02d}.json"
            if status_path.exists():
                try:
                    worker_status = json.loads(status_path.read_text(encoding="utf-8"))
                    done += max(0, int(worker_status.get("completed", start)) - start)
                    current = worker_status.get("current_root", current)
                except (OSError, ValueError, TypeError):
                    pass
        solved = len(list((a.out / "roots").glob("c*_r*/policy_range_mix.npy")))
        write_json(a.out / "status.json", {
            "stage": "solving_parallel", "completed": solved, "total": 200,
            "current_root": current, "workers": a.workers,
            "updated_utc": datetime.now(timezone.utc).isoformat()})
        time.sleep(5)

    codes = []
    for _, _, _, proc, stream in procs:
        codes.append(proc.wait())
        stream.close()
    if any(codes):
        write_json(a.out / "status.json", {"stage": "parallel_worker_failed",
                                           "worker_exit_codes": codes,
                                           "updated_utc": datetime.now(timezone.utc).isoformat()})
        return 1

    if a.solve_only:
        write_json(a.out / "status.json", {"stage": "selected_roots_complete",
                                           "completed": len(list((a.out / "roots").glob(
                                               "c*_r*/policy_range_mix.npy"))),
                                           "total": 200,
                                           "updated_utc": datetime.now(timezone.utc).isoformat()})
        return 0

    # Run the regular entry point over all roots; completed root artifacts are
    # skipped, and it then performs the normal paired evaluation.
    eval_cmd = common[:-1] + ["--start-index", "0", "--end-index", "200"]
    eval_proc = subprocess.run(eval_cmd)
    return int(eval_proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
