#!/usr/bin/env python3
"""Run the combined 18-claim arm with exact evaluations and a dashboard."""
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

ARM = "O_inverse_P"
FINAL_ITERATION = 20_000
KINDS = ("o4", "online", "current")
RUNNER = ROOT / "scripts/run_cfr_plus_18_neural_recipe_ablations.py"
MONITOR = ROOT / "scripts/monitor_cfr_plus_18_combined_recipe.py"


def evaluated(run: Path) -> bool:
    for kind in KINDS:
        ready_name = "READY.json" if kind == "o4" else f"{kind.upper()}_READY.json"
        ready = list((run / "policy_snapshots").glob(f"*/{ready_name}"))
        evaluations = run / f"evaluations_{kind}.jsonl"
        if len(ready) != FINAL_ITERATION // 500 or not evaluations.exists():
            return False
        if sum(1 for _ in evaluations.open(encoding="utf-8")) < len(ready):
            return False
    return True


def supervise(root: Path, traversal_batch_size: int, *, allow_exact: bool = False) -> None:
    (root / "STOP_EVALUATORS").unlink(missing_ok=True)
    command = [sys.executable, str(RUNNER)]
    variant_args = ["--allow-exact"] if allow_exact else []
    dashboard = start(root, "dashboard", [sys.executable, str(MONITOR),
                                           "--output-root", str(root), "--port", "8778"] + variant_args)
    evaluators = [start(root, f"eval_{kind}", command + [
        "eval", "--output-root", str(root), "--arm", ARM, "--kind", kind])
        for kind in KINDS]
    trainer = None
    try:
        summary_path = root / ARM / "summary.json"
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        if summary.get("status") != "complete" or summary.get("iteration") != FINAL_ITERATION:
            trainer = start(root, "train", command + [
                "train", "--output-root", str(root), "--arm", ARM,
                "--iterations", str(FINAL_ITERATION), "--regret-schedule", "inverse",
                "--traversal-batch-size", str(traversal_batch_size)] + variant_args)
            while trainer.poll() is None:
                if any(worker.poll() is not None for worker in evaluators):
                    (root / "PAUSE").touch()
                    raise RuntimeError("An exact evaluator exited; see logs/eval_*.log")
                if dashboard.poll() is not None:
                    (root / "PAUSE").touch()
                    raise RuntimeError("Dashboard exited; see logs/dashboard.log")
                time.sleep(10)
            code = trainer.returncode
            summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
            if code or summary.get("status") not in ("complete", "paused"):
                raise RuntimeError(f"Trainer exited {code}; see logs/train.log")
        if summary["status"] == "paused":
            print("Combined run paused", flush=True)
            return
        deadline = time.monotonic() + 2 * 3600
        while not evaluated(root / ARM):
            if time.monotonic() >= deadline:
                raise TimeoutError("Exact evaluations did not finish within two hours")
            if any(worker.poll() is not None for worker in evaluators):
                raise RuntimeError("An exact evaluator exited early; see logs/eval_*.log")
            time.sleep(20)
        print("Combined run and exact evaluations complete", flush=True)
    finally:
        (root / "STOP_EVALUATORS").touch()
        if trainer is not None and trainer.poll() is None:
            trainer.terminate()
            try:
                trainer.wait(timeout=120)
            except subprocess.TimeoutExpired:
                trainer.kill()
                trainer.wait()
        for worker in evaluators:
            try:
                worker.wait(timeout=120)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
        if dashboard.poll() is not None:
            print("Dashboard exited; see logs/dashboard.log", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--control-dir", type=Path)
    parser.add_argument("--allow-exact", action="store_true",
                        help="Run 18e without importing ordinary-game control scores")
    parser.add_argument("--shared-lock-root", type=Path, required=True)
    parser.add_argument("--traversal-batch-size", type=int, default=512)
    args = parser.parse_args()
    if args.traversal_batch_size <= 0:
        parser.error("Traversal batch size must be positive")
    root = args.output_root.resolve()
    manifest = root / ARM / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()).get("allow_exact", False) != args.allow_exact:
        parser.error("Output root contains a different game; choose a new directory")
    if args.allow_exact and (args.control_dir is not None or (root / "O_inverse").exists()):
        parser.error("18e must not use the ordinary-game O-inverse control")
    if not args.allow_exact and args.control_dir is None:
        parser.error("Ordinary 18 claims requires --control-dir")
    root.mkdir(parents=True, exist_ok=True)
    if args.control_dir is not None:
        control = args.control_dir.resolve(strict=True)
        if not (control / "evaluations_o4.jsonl").is_file():
            parser.error(f"Missing O-inverse control evaluations: {control}")
        link = root / "O_inverse"
        if (link.exists() or link.is_symlink()) and link.resolve() != control:
            parser.error(f"Control symlink points elsewhere: {link}")
        if not link.exists():
            link.symlink_to(control, target_is_directory=True)
    os.environ["RECIPE_SHARED_LOCK_ROOT"] = str(args.shared_lock_root.resolve())

    def stop(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with exclusive_run(root):
        supervise(root, args.traversal_batch_size, allow_exact=args.allow_exact)


if __name__ == "__main__":
    main()
