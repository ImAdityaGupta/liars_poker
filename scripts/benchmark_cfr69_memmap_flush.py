"""Measure full-size continuation-table flush overhead without touching the run."""
from __future__ import annotations

import argparse
from pathlib import Path
import tempfile
import time

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parent", type=Path, required=True)
    ap.add_argument("--trials", type=int, default=20)
    args = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix="flush_pilot_", dir=args.parent) as folder:
        values = np.lib.format.open_memmap(Path(folder) / "values.npy", mode="w+",
                                           dtype="float16", shape=(52394, 14160))
        data = np.ones(14160, dtype=np.float16)
        durations = []
        for trial in range(args.trials):
            for offset in range(5):
                values[trial * 5 + offset] = data
            start = time.perf_counter()
            values.flush()
            durations.append(time.perf_counter() - start)
        print({"trials": args.trials, "seconds_total": sum(durations),
               "seconds_median": float(np.median(durations)),
               "seconds_max": max(durations)}, flush=True)


if __name__ == "__main__":
    main()
