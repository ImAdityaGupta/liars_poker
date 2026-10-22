"""Time per-history RNG and storage outside suffix simulation."""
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
    with tempfile.TemporaryDirectory(prefix="bookkeeping_pilot_", dir=args.parent) as folder:
        values = np.lib.format.open_memmap(Path(folder) / "values.npy", mode="w+",
                                           dtype="float16", shape=(52394, 14160))
        samples = np.ones(14160 * 16, dtype=np.float32)
        timings = {"rng": 0.0, "mean_write": 0.0, "flush": 0.0}
        for trial in range(args.trials):
            t0 = time.perf_counter()
            rng = np.random.default_rng(np.random.SeedSequence([20261022, trial]))
            draws = rng.random((len(samples), 69), dtype=np.float32)
            timings["rng"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            values[trial] = samples.reshape(14160, 16).mean(axis=1)
            timings["mean_write"] += time.perf_counter() - t0
            if trial % 5 == 4:
                t0 = time.perf_counter()
                values.flush()
                timings["flush"] += time.perf_counter() - t0
            del draws
        print({key: value / args.trials for key, value in timings.items()}, flush=True)


if __name__ == "__main__":
    main()
