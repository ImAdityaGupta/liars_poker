"""Paired end-to-end Q column pilots with complete worker phase accounting."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--count", type=int, default=128)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cuda-cache-policy", default="checkpoint")
    ap.add_argument("--checkpoint-every", type=int, default=5)
    ap.add_argument("--draw-buffer", default="allocate")
    ap.add_argument("--numpy-hugepages", choices=("default", "off"), default="default")
    ap.add_argument("--group-kernel", default="python")
    ap.add_argument("--recycle", type=int, default=0)
    ap.add_argument("--panel", choices=("uniform", "frontier", "early"), default="uniform")
    args = ap.parse_args()
    root = Path("artifacts/cfr69_q_end_to_end_20261024")
    root.mkdir(exist_ok=True, parents=True)
    if args.panel == "uniform":
        # One root drawn per equal-size stratum across the full public index space.
        edges = np.linspace(0, 52394, args.count + 1, dtype=int)
        rng = np.random.default_rng(20261024)
        indices = [int(rng.integers(lo, hi)) for lo, hi in zip(edges[:-1], edges[1:])]
    elif args.panel == "frontier":
        indices = list(range(30770, 30770 + args.count))
    else:
        indices = list(range(198, 198 + args.count))
    output = root / args.tag
    command = [sys.executable, "-u", "scripts/build_cfr69_p2_p1_d1_column.py",
               "--blueprint", "artifacts/cfr69_opening_rollout_bench_20261020/base_policy",
               "--snapshot", "artifacts/cfr69_p2_nested_meta_20261023/solve_q01/snapshot_02000",
               "--base-table", "artifacts/cfr69_nested_meta_20261021/leaf_table_bj_16",
               "--output", str(output), "--reps", "16", "--workers", str(args.workers),
               "--checkpoint-every", str(args.checkpoint_every),
               "--cuda-cache-policy", args.cuda_cache_policy,
               "--draw-buffer", args.draw_buffer,
               "--group-kernel", args.group_kernel,
               "--max-new-items-per-worker", str(args.recycle), "--max-batch-histories", "512",
               "--fetch-mode", "gpu_features", "--cache-mode", "reset",
               "--choice-kernel", "native", "--root-timings", "--indices", *map(str, indices)]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONPATH=str(Path.cwd()))
    if args.numpy_hugepages == "off":
        env["NUMPY_MADVISE_HUGEPAGE"] = "0"
    start = time.perf_counter()
    with (root / f"{args.tag}.log").open("w") as log:
        subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    paths = list(output.glob("session_*.json")) or list(output.glob("worker_*.json"))
    workers = [json.loads(p.read_text()) for p in paths]
    phases = {key: sum(w["phase_seconds"][key] for w in workers)
              for key in workers[0]["phase_seconds"]}
    report = {"tag": args.tag, "wall_seconds": time.perf_counter() - start,
              "roots": args.count, "workers": args.workers, "phase_worker_seconds": phases,
              "phase_seconds_per_root": {k: v / args.count for k, v in phases.items()},
              "initialization_worker_seconds": sum(w["initialization_seconds"] for w in workers),
              "max_rss_gb": max(w["rss_bytes"] for w in workers) / 1e9,
              "max_peak_rss_gb": max(w.get("peak_rss_bytes", 0) for w in workers) / 1e9,
              "max_cuda_reserved_gb": max(w["cuda_reserved_bytes"] for w in workers) / 1e9,
              "responder_network_seconds": sum(w["responder_network_seconds"] for w in workers),
              "responder_score_seconds": sum(w["responder_choice_score_seconds"] for w in workers),
              "later_group_seconds": sum(w["later_group_seconds"] for w in workers)}
    report["draw_cpu_seconds"] = sum(w.get("draw_cpu_seconds", 0) for w in workers)
    report["draw_seed_seconds"] = sum(w.get("draw_seed_seconds", 0) for w in workers)
    (root / f"{args.tag}.summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
