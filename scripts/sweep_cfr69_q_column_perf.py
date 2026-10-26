"""Isolated Q continuation sweep; run only while the shared GPU is otherwise idle.

The small grid includes high responder groups and forward caps deliberately.
Every case starts a fresh process and writes to a separate output directory.
This prepares a benchmark; invoking this script is a separate operational step.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


def run_case(args: argparse.Namespace, *, group: int, cap: int, reps: int,
             mode: str, repeat: int, index: int) -> dict:
    tag = f"r{reps}_i{index}_{mode}_g{group}_c{cap}_rep{repeat}"
    output = args.output / tag
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    output.mkdir()
    command = [
        sys.executable, "-u", str(Path(__file__).with_name(
            "build_cfr69_p2_p1_d1_column.py")),
        "--blueprint", str(args.blueprint), "--snapshot", str(args.snapshot),
        "--base-table", str(args.base_table), "--output", str(output),
        "--indices", str(index), "--reps", str(reps), "--workers", "1",
        "--worker-id", "0", "--checkpoint-every", "1",
        "--fetch-mode", mode, "--responder-history-batch", str(group),
        "--max-batch-histories", str(cap),
    ]
    started = time.perf_counter()
    result = subprocess.run(command, text=True, capture_output=True,
                            check=False)
    record = {"tag": tag, "mode": mode, "group": group, "cap": cap,
              "reps": reps, "repeat": repeat, "index": index,
              "exit_code": result.returncode,
              "process_seconds": time.perf_counter() - started}
    if result.returncode == 0:
        progress = json.loads((output / "worker_0.json").read_text())
        for key in ("last_root_seconds", "rollout_seconds",
                    "first_choice_seconds", "responder_network_rows",
                    "later_choice_seconds", "later_choice_visits",
                    "later_choice_unique"):
            record[key] = progress.get(key)
    (output / "stdout.log").write_text(result.stdout, encoding="utf-8")
    (output / "stderr.log").write_text(result.stderr, encoding="utf-8")
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--m-snapshot", type=Path,
                        help="M08 snapshot for a same-root M responder timing")
    parser.add_argument("--base-table", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot-index", type=int, default=198)
    parser.add_argument("--production-index", type=int, default=198)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--production-reps", type=int, default=16)
    parser.add_argument("--top", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary = args.output / "sweep.jsonl"
    if summary.exists():
        raise FileExistsError(f"Refusing to overwrite {summary}")
    if args.repeats < 1 or args.production_reps < 1 or args.top < 1:
        parser.error("Repeat, replicate, and top counts must be positive")

    # At group=32 a large cap may never bind. Cross it with much larger groups.
    grid = [(32, 512), (32, 4096), (64, 2048), (64, 8192),
            (128, 2048), (128, 4096), (128, 8192), (128, 16384),
            (256, 4096), (256, 8192), (256, 16384)]
    cases = [("original", 32, 32)] + [("vectorized", g, c) for g, c in grid]
    rows = []

    def record_case(mode: str, group: int, cap: int, reps: int,
                    repeat: int, index: int) -> None:
        row = run_case(args, mode=mode, group=group, cap=cap, reps=reps,
                       repeat=repeat, index=index)
        rows.append(row)
        with summary.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)

    for repeat in range(args.repeats):
        # Rotate case order so repeated timings do not all favor one GPU state.
        ordered = cases[repeat % len(cases):] + cases[:repeat % len(cases)]
        for mode, group, cap in ordered:
            record_case(mode, group, cap, 1, repeat, args.pilot_index)

    ranked = []
    for mode, group, cap in cases:
        successful = [r["last_root_seconds"] for r in rows
                      if r["mode"] == mode and r["group"] == group and
                      r["cap"] == cap and r["reps"] == 1 and
                      r["exit_code"] == 0]
        if len(successful) == args.repeats:
            ranked.append((sum(successful) / len(successful), mode, group, cap))
    ranked.sort()
    selected = [("original", 32, 32)]
    selected.extend((mode, group, cap) for _, mode, group, cap in ranked
                    if mode == "vectorized" and (mode, group, cap) not in selected)
    selected = selected[:args.top + 1]
    print(json.dumps({"production_candidates": selected}), flush=True)
    for repeat in range(args.repeats):
        for mode, group, cap in selected:
            record_case(mode, group, cap, args.production_reps, repeat,
                        args.production_index)
    if args.m_snapshot is not None:
        for repeat in range(args.repeats):
            output = args.output / f"m_r{args.production_reps}_i{args.production_index}_rep{repeat}"
            if output.exists():
                raise FileExistsError(f"Refusing to overwrite {output}")
            command = [sys.executable, "-u", str(Path(__file__).with_name(
                "build_cfr69_nested_full_d1_column.py")),
                "--blueprint", str(args.blueprint), "--snapshot", str(args.m_snapshot),
                "--base-table", str(args.base_table), "--output", str(output),
                "--indices", str(args.production_index),
                "--reps", str(args.production_reps), "--workers", "1",
                "--checkpoint-every", "1"]
            started = time.perf_counter()
            result = subprocess.run(command, text=True, capture_output=True,
                                    check=False)
            output.mkdir(exist_ok=True)
            (output / "stdout.log").write_text(result.stdout, encoding="utf-8")
            (output / "stderr.log").write_text(result.stderr, encoding="utf-8")
            row = {"tag": output.name, "mode": "M", "repeat": repeat,
                   "reps": args.production_reps, "index": args.production_index,
                   "exit_code": result.returncode,
                   "process_seconds": time.perf_counter() - started}
            if result.returncode == 0:
                progress = json.loads((output / "progress.json").read_text())
                row["responder_network_rows"] = progress.get("responder_network_rows")
                row["rollout_seconds"] = progress.get("rollout_seconds_session")
                row["first_choice_seconds"] = progress.get("first_choice_seconds_session")
            with summary.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)

    # Q candidates use identical deals and draw seeds. Report any numerical or
    # action-selection differences rather than treating speed alone as success.
    checks = []
    for reps, index in ((1, args.pilot_index),
                        (args.production_reps, args.production_index)):
        reference = args.output / f"r{reps}_i{index}_original_g32_c32_rep0" / "values.npy"
        if not reference.exists():
            continue
        expected = np.load(reference, mmap_mode="r").astype(np.float32)
        for row in rows:
            if (row["mode"] != "vectorized" or row["exit_code"] != 0 or
                    row["reps"] != reps or row["index"] != index):
                continue
            actual = np.load(args.output / row["tag"] / "values.npy",
                             mmap_mode="r").astype(np.float32)
            difference = np.abs(actual - expected)
            checks.append({"tag": row["tag"],
                           "changed_entries": int(np.count_nonzero(difference)),
                           "max_abs": float(difference.max())})
    (args.output / "correctness.json").write_text(
        json.dumps(checks, indent=2), encoding="utf-8")
    print(json.dumps({"correctness_checks": checks}), flush=True)


if __name__ == "__main__":
    main()
