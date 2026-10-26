#!/usr/bin/env python3
"""Run the C/F/O wave, then P; restartable after a VM or tmux restart."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts/run_cfr_plus_18_neural_recipe_ablations.py"
MONITOR = ROOT / "scripts/monitor_cfr_plus_18_neural_recipe_ablations.py"
KINDS = ("o4", "online", "current")
ARMS = ("C", "F", "O", "P")


@contextmanager
def exclusive_run(root: Path):
    with (root / ".supervisor.lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
        else:
            import fcntl
        try:
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another supervisor is already active for {root}") from exc
        try:
            yield
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)


def start(root: Path, name: str, command: list[str]) -> subprocess.Popen:
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    handle = (logs / f"{name}.log").open("ab", buffering=0)
    try:
        return subprocess.Popen(command, cwd=ROOT, stdout=handle,
                                stderr=subprocess.STDOUT, start_new_session=True)
    finally:
        handle.close()


def summary(root: Path, arm: str) -> dict:
    try:
        return json.loads((root / arm / "summary.json").read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def final_policies(root: Path, arm: str) -> bool:
    state = summary(root, arm)
    iteration = (state.get("iteration", 20_000)
                 if arm == "O" and state.get("status") == "complete_early"
                 else 20_000)
    directory = root / arm / "policy_snapshots" / f"{iteration:05d}"
    return all((directory / name).is_dir() for name in
               ("online_policy", "current_policy", "average_policy"))


def evaluated(root: Path) -> bool:
    for arm in ARMS:
        run = root / arm
        for kind in KINDS:
            ready = list((run / "policy_snapshots").glob(
                "*/READY.json" if kind == "o4" else f"*/{kind.upper()}_READY.json"))
            if not ready:
                return False
            path = run / f"evaluations_{kind}.jsonl"
            if not path.exists() or sum(1 for _ in path.open()) < len(ready):
                return False
    return True


def run_wave(root: Path, arms: tuple[str, ...], base: list[str]) -> bool:
    jobs = {}
    for arm in arms:
        if summary(root, arm).get("status") in ("complete", "complete_early"):
            continue
        jobs[arm] = start(root, f"train_{arm}", base + ["train", "--output-root",
                            str(root), "--arm", arm])
    try:
        while jobs:
            for arm, proc in list(jobs.items()):
                code = proc.poll()
                if code is None:
                    continue
                del jobs[arm]
                state = summary(root, arm).get("status")
                if code or state not in ("complete", "complete_early", "paused"):
                    raise RuntimeError(f"{arm} stopped with exit={code}, status={state}; see logs/train_{arm}.log")
                if state == "paused":
                    (root / "PAUSE").touch()
            if jobs:
                time.sleep(10)
    finally:
        for peer in jobs.values():
            if peer.poll() is None:
                peer.terminate()
        for peer in jobs.values():
            try:
                peer.wait(timeout=120)
            except subprocess.TimeoutExpired:
                peer.kill()
                peer.wait()
    return all(summary(root, arm).get("status") in ("complete", "complete_early")
               for arm in arms)


def supervise(root: Path) -> None:
    (root / "STOP_EVALUATORS").unlink(missing_ok=True)
    base = [sys.executable, str(RUNNER)]
    monitor = start(root, "dashboard", [sys.executable, str(MONITOR),
                    "--output-root", str(root), "--port", "8775"])
    workers = {}
    for arm in ARMS:
        for kind in KINDS:
            workers[(arm, kind)] = start(root, f"eval_{arm}_{kind}", base +
                ["eval", "--output-root", str(root), "--arm", arm, "--kind", kind])
    try:
        if not run_wave(root, ("C", "F", "O"), base):
            print("Wave 1 paused", flush=True)
            return
        if not all(final_policies(root, arm) for arm in ("C", "F", "O")):
            raise RuntimeError("Wave 1 final policies are incomplete")
        if shutil.disk_usage(root).free < 10 * 1024**3:
            for arm in ("C", "F", "O"):
                (root / arm / "latest_checkpoint.pt").unlink(missing_ok=True)
            print("Removed completed wave-1 rolling checkpoints after preserving final policies", flush=True)
        if not run_wave(root, ("P",), base):
            print("Wave 2 paused", flush=True)
            return
        deadline = time.monotonic() + 2 * 3600
        while time.monotonic() < deadline and not evaluated(root):
            failed = [name for name, proc in workers.items() if proc.poll() is not None]
            if failed:
                raise RuntimeError(f"Evaluation worker exited early: {failed}")
            time.sleep(20)
        if not evaluated(root):
            raise TimeoutError("Exact evaluations did not finish within 2 hours")
        print("All four arms and exact evaluations complete", flush=True)
    finally:
        (root / "STOP_EVALUATORS").touch()
        for proc in workers.values():
            try:
                proc.wait(timeout=180)
            except subprocess.TimeoutExpired:
                proc.terminate()
                proc.wait(timeout=30)
        # Leave the dashboard up so the finished results remain available.
        if monitor.poll() is not None:
            print("Dashboard exited; see logs/dashboard.log", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    def stop(_signum, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with exclusive_run(root):
        supervise(root)


if __name__ == "__main__":
    main()
