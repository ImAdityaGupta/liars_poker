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

from scripts.run_cfr_plus_18_neural_o4_cpu import atomic_json, utc


ARMS = {
    "E42": {"schedule": [69, 4, 2], "initial_k": 8192, "batch": 1024, "fraction": 0.8},
    "E82": {"schedule": [69, 8, 2], "initial_k": 4800, "batch": 1024, "fraction": 0.8},
    "E43": {"schedule": [69, 4, 3], "initial_k": 5888, "batch": 1024, "fraction": 0.8},
    "E20": {"schedule": [69, 20, 10, 2], "initial_k": 1216, "batch": 128, "fraction": 0.5},
}


def block_plan(total=120, block=15):
    target = block
    while target <= total:
        for arm in ARMS:
            yield arm, target
        target += block


def child_command(root, arm, target):
    recipe = ARMS[arm]
    return [sys.executable, "-u", str(ROOT / "scripts/run_cfr_plus_69_sparse_adaptive.py"),
            "--run-dir", str(root / arm), "--action-schedule", *map(str, recipe["schedule"]),
            "--k-start", str(recipe["initial_k"]), "--k-end", str(recipe["initial_k"]),
            "--edge-target", "10000000", "--edge-max-k", "32768",
            "--edge-record-fraction", str(recipe["fraction"]), "--edge-run-minutes", "120",
            "--regret-lr-mode", "fixed", "--regret-fixed-lr", "1e-4",
            "--traversal-batch-size", str(recipe["batch"]), "--snapshot-minutes", "15",
            "--stop-training-minutes", str(target)]


def run(args):
    args.run_root.mkdir(parents=True, exist_ok=True)
    state_path = args.run_root / "edge_allocation_status.json"
    stop = [False]
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))
    environment = os.environ.copy()
    environment["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    rounds = list(block_plan())
    for index, (arm, target) in enumerate(rounds):
        summary_path = args.run_root / arm / "summary.json"
        prior = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        ready = args.run_root / arm / "snapshots" / f"{target:04d}m" / "READY.json"
        if (prior.get("measured_training_s", 0) >= target * 60
                and prior.get("status") in {"block_complete", "target_reached", "paused"}
                and ready.exists()):
            continue
        if stop[0] or (args.run_root / "PAUSE").exists():
            break
        atomic_json(state_path, {"status": "running", "active_arm": arm,
                    "block_target_min": target, "blocks_total": len(rounds),
                    "blocks_completed": index, "target_min_per_arm": 120,
                    "arms": ARMS, "updated_utc": utc()})
        directory = args.run_root / arm
        directory.mkdir(exist_ok=True)
        with (directory / "train.log").open("a") as log:
            child = subprocess.Popen(child_command(args.run_root, arm, target), cwd=ROOT,
                                     env=environment, stdout=log, stderr=subprocess.STDOUT)
            while child.poll() is None:
                if stop[0] or (args.run_root / "PAUSE").exists():
                    child.terminate()
                    child.wait()
                    break
                time.sleep(5)
        if stop[0] or (args.run_root / "PAUSE").exists():
            break
        if child.returncode:
            raise RuntimeError(f"{arm} block {target}m failed with exit {child.returncode}; see {directory / 'train.log'}")
        summary = json.loads(summary_path.read_text())
        if summary["measured_training_s"] < target * 60:
            raise RuntimeError(f"{arm} stopped before its {target}m block target")
    atomic_json(state_path, {"status": "paused" if stop[0] or (args.run_root / "PAUSE").exists() else "complete",
                "active_arm": None, "target_min_per_arm": 120, "arms": ARMS, "updated_utc": utc()})


def main():
    parser = argparse.ArgumentParser(description="Rotate four edge-matched 69-claim arms, 15m at a time to 120m each")
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    args.run_root = args.run_root.resolve()
    try:
        run(args)
    except Exception as error:
        atomic_json(args.run_root / "edge_allocation_status.json",
                    {"status": "failed", "error": str(error), "updated_utc": utc()})
        raise


if __name__ == "__main__":
    main()
