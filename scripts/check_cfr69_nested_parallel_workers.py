"""Smoke two shared-table workers against the saved three-history pilot."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_cfr69_nested_table_first import write_json


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--base-table", type=Path, required=True)
    ap.add_argument("--pilot", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.pilot / "public_indices.npy", args.output / "public_indices.npy")
    target = np.load(args.pilot / "values.npy", mmap_mode="r")
    values = np.lib.format.open_memmap(args.output / "values.npy", mode="w+",
                                       dtype="float16", shape=target.shape)
    values[:] = np.nan
    values.flush()
    del values
    write_json(args.output / "progress.json", {"stage": "full_d1_column",
               "status": "running", "completed_histories": 0,
               "total_histories": len(target), "reps": 16,
               "elapsed_seconds": 0.0})
    command = [sys.executable, "-u", "scripts/parallel_build_cfr69_nested_full_d1.py",
               "--blueprint", str(args.blueprint), "--snapshot", str(args.snapshot),
               "--base-table", str(args.base_table), "--output", str(args.output),
               "--workers", "2", "--reps", "16", "--checkpoint-every", "1"]
    subprocess.run(command, cwd=ROOT, check=True)
    actual = np.load(args.output / "values.npy")
    difference = np.abs(actual.astype(np.float32) - target.astype(np.float32))
    report = {"max_abs": float(difference.max()),
              "nonfinite": int(np.count_nonzero(~np.isfinite(actual))),
              "different_rows": int(np.count_nonzero(np.any(difference > 1e-3, axis=1)))}
    write_json(args.output / "comparison.json", report)
    print(json.dumps(report), flush=True)
    if report["nonfinite"] or report["max_abs"] > 1e-3:
        raise AssertionError("Parallel workers differed from the single-worker pilot")


if __name__ == "__main__":
    main()
