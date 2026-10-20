#!/usr/bin/env python3
"""Wait for the LR screen selection, then extend its two leaders to 120m."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, value: dict) -> None:
    staged = path.with_name(path.name + ".tmp")
    staged.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(staged, path)


def publish_status(args: argparse.Namespace, state: dict) -> None:
    path = args.run_root / "continuation_status.json"
    atomic_json(path, {**state, "updated_utc": utc()})
    remote_tmp = f"{args.eval_root}/continuation_status.json.tmp"
    subprocess.run([
        "scp", "-i", str(args.ssh_key), "-o", "BatchMode=yes", "-P", str(args.eval_port),
        str(path), f"root@{args.eval_host}:{remote_tmp}",
    ], check=True)
    subprocess.run([
        "ssh", "-i", str(args.ssh_key), "-o", "BatchMode=yes", "-p", str(args.eval_port),
        f"root@{args.eval_host}", f"mv '{remote_tmp}' '{args.eval_root}/continuation_status.json'",
    ], check=True)


def get_plan(args: argparse.Namespace) -> dict | None:
    result = subprocess.run([
        "ssh", "-i", str(args.ssh_key), "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
        "-p", str(args.eval_port), f"root@{args.eval_host}",
        f"cat '{args.eval_root}/continuation_plan.json'",
    ], capture_output=True, text=True)
    if result.returncode:
        return None
    try:
        return json.loads(result.stdout)
    except ValueError:
        return None


def run_continuation(run_root: Path, arm: str, target_total_min: int,
                     snapshot_cadence_minutes: float | None = None) -> None:
    environment = os.environ.copy()
    environment["PYTHON"] = sys.executable
    command = [
        "bash", str(ROOT / "scripts" / "launch_cfr_plus_69_lr_screen.sh"),
        str(run_root), arm, str(run_root / "prefix"), str(target_total_min),
    ]
    if snapshot_cadence_minutes is not None:
        command.append(str(snapshot_cadence_minutes))
    subprocess.run(command, cwd=ROOT, env=environment, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--eval-host", required=True)
    parser.add_argument("--eval-port", type=int, required=True)
    parser.add_argument("--ssh-key", type=Path, required=True)
    parser.add_argument("--eval-root", required=True)
    parser.add_argument("--target-total-min", type=int, default=125)
    parser.add_argument("--snapshot-cadence-minutes", type=float, default=15)
    parser.add_argument("--poll-seconds", type=float, default=30)
    args = parser.parse_args()
    args.run_root = args.run_root.resolve()
    state = {"status": "waiting_for_L10_and_evaluator_selection", "selected_arms": []}
    publish_status(args, state)
    plan = None
    while plan is None:
        plan = get_plan(args)
        if plan is None:
            time.sleep(args.poll_seconds)
    arms = plan.get("selected_arms", [])
    if len(arms) != 2 or any(arm not in {"L1", "L3", "L10"} for arm in arms):
        raise ValueError(f"Invalid continuation plan: {plan}")
    state = {"status": "queued", "selected_arms": arms,
             "selection_scores": plan.get("scores", {}),
             "continuation_target_min": 120,
             "snapshot_cadence_minutes": args.snapshot_cadence_minutes,
             "selection_rule": plan.get("selection_rule")}
    publish_status(args, state)
    for arm in arms:
        state = {**state, "status": "running", "active_arm": arm}
        publish_status(args, state)
        try:
            run_continuation(args.run_root, arm, args.target_total_min,
                             args.snapshot_cadence_minutes)
        except Exception as exc:
            publish_status(args, {**state, "status": "failed", "error": str(exc)})
            raise
        summary = json.loads((args.run_root / arm / "summary.json").read_text(encoding="utf-8"))
        if summary.get("status") != "target_reached":
            publish_status(args, {**state, "status": "paused"})
            return
        state = {**state, "status": "arm_complete", "active_arm": None,
                 "completed_arms": [*state.get("completed_arms", []), arm]}
        publish_status(args, state)
    publish_status(args, {**state, "status": "complete", "active_arm": None})


if __name__ == "__main__":
    main()
