#!/usr/bin/env python3
"""Run paired low/control regret-rate forks and their exact evaluations."""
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
from scripts.supervise_cfr_plus_18_neural_recipe_ablations import exclusive_run, start

RUNNER = ROOT / "scripts/run_cfr_plus_18_neural_recipe_ablations.py"
MONITOR = ROOT / "scripts/monitor_cfr_plus_18_c_continuations.py"
ARMS = {"C_plus_lo": 1e-4, "C_plus_hi": 1e-3}
KINDS = ("o4", "online", "current")
FINAL_ITERATION = 24_000


def complete(root: Path, arm: str) -> bool:
    path = root / arm / "summary.json"
    if not path.exists():
        return False
    summary = json.loads(path.read_text())
    return summary.get("status") == "complete" and summary.get("iteration") == FINAL_ITERATION


def evaluated(root: Path) -> bool:
    for arm in ARMS:
        run = root / arm
        for kind in KINDS:
            ready_name = "READY.json" if kind == "o4" else f"{kind.upper()}_READY.json"
            ready = list((run / "policy_snapshots").glob(f"*/{ready_name}"))
            if len(ready) != 8:
                return False
            path = run / f"evaluations_{kind}.jsonl"
            if not path.exists() or sum(1 for _ in path.open()) < len(ready):
                return False
    return True


def supervise(root: Path, source: Path, shared_lock_root: Path) -> None:
    (root / "STOP_EVALUATORS").unlink(missing_ok=True)
    base = [sys.executable, str(RUNNER)]
    monitor = start(root, "dashboard", [sys.executable, str(MONITOR),
                                         "--output-root", str(root), "--port", "8776"])
    workers = [start(root, f"eval_{arm}_{kind}", base + [
        "eval", "--output-root", str(root), "--arm", arm, "--kind", kind])
        for arm in ARMS for kind in KINDS]
    trainers = {}
    try:
        for arm, lr in ARMS.items():
            if not complete(root, arm):
                # start() inherits the shared lock path from this process.
                trainers[arm] = start(root, f"train_{arm}", base + [
                    "train", "--output-root", str(root), "--arm", arm,
                    "--iterations", str(FINAL_ITERATION), "--resume-from", str(source),
                    "--regret-lr", str(lr)])
        while trainers:
            for arm, process in list(trainers.items()):
                code = process.poll()
                if code is None:
                    continue
                del trainers[arm]
                if code or not complete(root, arm):
                    raise RuntimeError(f"{arm} exited {code}; see logs/train_{arm}.log")
                print(f"{arm} complete", flush=True)
            if trainers:
                if (root / "PAUSE").exists():
                    print("Pause requested; waiting for rolling checkpoints", flush=True)
                time.sleep(10)
        deadline = time.monotonic() + 2 * 3600
        while not evaluated(root):
            if time.monotonic() >= deadline:
                raise TimeoutError("Exact evaluation did not finish within 2 hours")
            if any(worker.poll() is not None for worker in workers):
                raise RuntimeError("An exact evaluator exited early; see its log")
            time.sleep(20)
        print("Both continuations and all exact evaluations complete", flush=True)
    finally:
        (root / "STOP_EVALUATORS").touch()
        for process in trainers.values():
            if process.poll() is None:
                process.terminate()
        for process in [*trainers.values(), *workers]:
            try:
                process.wait(timeout=120)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if monitor.poll() is not None:
            print("Dashboard exited; see logs/dashboard.log", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--shared-lock-root", type=Path, required=True)
    args = parser.parse_args()
    root, source = args.output_root.resolve(), args.source.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if not source.is_file():
        raise FileNotFoundError(source)
    os.environ["RECIPE_SHARED_LOCK_ROOT"] = str(args.shared_lock_root.resolve())
    def stop(_signum, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with exclusive_run(root):
        supervise(root, source, args.shared_lock_root)


if __name__ == "__main__":
    main()
