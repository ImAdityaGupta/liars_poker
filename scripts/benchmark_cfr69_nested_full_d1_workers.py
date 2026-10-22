"""Compare full-D1 continuation builders on the same public histories."""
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--base-table", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--indices", type=int, nargs="+", default=[330, 331, 332, 333,
                    10000, 10001, 20000, 30000, 40000, 52393])
    ap.add_argument("--counts", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--responder-cache-size", type=int, default=50_000)
    ap.add_argument("--later-choice-cache-size", type=int, default=50_000)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    selected = np.asarray(sorted(set(args.indices)), dtype=np.int32)
    baseline = None
    reports = []
    for workers in args.counts:
        table = args.output / f"workers_{workers}"
        table.mkdir(parents=True, exist_ok=True)
        common = ["--blueprint", str(args.blueprint), "--snapshot", str(args.snapshot),
                  "--base-table", str(args.base_table), "--output", str(table),
                  "--reps", "16", "--checkpoint-every", "1",
                  "--responder-cache-size", str(args.responder_cache_size),
                  "--later-choice-cache-size", str(args.later_choice_cache_size)]
        if workers == 1:
            command = [sys.executable, "-u", "scripts/build_cfr69_nested_full_d1_column.py",
                       *common, "--indices", *map(str, selected)]
        else:
            np.save(table / "public_indices.npy", selected)
            values = np.lib.format.open_memmap(table / "values.npy", mode="w+",
                                               dtype="float16", shape=(len(selected), 14160))
            values[:] = np.nan
            values.flush()
            del values
            write_json(table / "progress.json", {"status": "running",
                       "completed_histories": 0, "total_histories": len(selected),
                       "reps": 16, "elapsed_seconds": 0.0})
            command = [sys.executable, "-u", "scripts/parallel_build_cfr69_nested_full_d1.py",
                       *common, "--workers", str(workers)]
        start = time.perf_counter()
        with (table / "benchmark.log").open("w", encoding="utf-8") as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                           check=True)
        seconds = time.perf_counter() - start
        values = np.asarray(np.load(table / "values.npy"), dtype=np.float32)
        if not np.isfinite(values).all():
            raise AssertionError(f"Nonfinite output with {workers} workers")
        if baseline is None:
            baseline = values
            max_abs = 0.0
        else:
            max_abs = float(np.max(np.abs(values - baseline)))
            if max_abs > 1e-3:
                raise AssertionError(f"Worker count {workers} changed values: {max_abs}")
        report = {"workers": workers, "histories": len(selected),
                  "seconds": seconds, "histories_per_second": len(selected) / seconds,
                  "max_abs_vs_single": max_abs}
        reports.append(report)
        write_json(args.output / "results.json", reports)
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
