"""Compare CPU and GPU generation of nested suffix rollout draws."""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trials", type=int, default=8)
    args = ap.parse_args()
    shape = (14160 * 16, 69)
    torch.set_num_threads(1)
    # Warm up both allocators and kernels before timing.
    np.random.default_rng(0).random(shape, dtype=np.float32)
    torch.rand(shape, device="cuda")
    torch.cuda.synchronize()
    cpu = []
    gpu = []
    for trial in range(args.trials):
        t = time.perf_counter()
        np.random.default_rng(trial).random(shape, dtype=np.float32)
        cpu.append(time.perf_counter() - t)
        generator = torch.Generator(device="cuda").manual_seed(20261022 + trial)
        t = time.perf_counter()
        draws = torch.rand(shape, generator=generator, device="cuda")
        torch.cuda.synchronize()
        gpu.append(time.perf_counter() - t)
        del draws
    print({"cpu_mean_seconds": float(np.mean(cpu)),
           "gpu_mean_seconds": float(np.mean(gpu)),
           "gpu_peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30},
          flush=True)


if __name__ == "__main__":
    main()
