"""Build P1 J/B and exact P1 Call/B values at the three-claim cut.

The existing nested B/J table already contains the B/B column.  Workers own
disjoint public-history rows, so no GPU synchronization or write locks are
needed.  The table is restartable from each worker's progress file.
"""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.benchmark_cfr69_grouped_leaf_rollouts import grouped_first_rollout
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout
from scripts.run_cfr69_nested_table_first import write_json


@torch.inference_mode()
def p1_call_value(engine: BatchedOpeningRollout, triple: tuple[int, int, int],
                  pairs: np.ndarray) -> np.ndarray:
    """Integrate P2's B action and immediately call any P2 raise."""
    k = engine.n_claims
    n = len(engine.hands)
    c, r, a = triple
    history = torch.zeros((n, k), device="cuda")
    history[:, (c, r, a)] = 1
    features = torch.cat((engine.hand_features, history), dim=1)
    logits = engine.model[1](features)
    logits[:, 1:a + 2] = -torch.inf
    probs = torch.softmax(logits, dim=1)
    h0 = torch.as_tensor(pairs[:, 0].astype(np.int64), device="cuda")
    h1 = torch.as_tensor(pairs[:, 1].astype(np.int64), device="cuda")
    sign = torch.where(engine.truth[a, h0, h1], 1.0, -1.0)
    result = probs[h1, 0] * sign
    if a + 1 < k:
        claims = torch.arange(a + 1, k, device="cuda")
        signs = torch.where(engine.truth[claims[:, None], h0[None, :],
                                       h1[None, :]], -1.0, 1.0)
        result += (probs[h1[:, None], claims[None, :] + 1] *
                   signs.transpose(0, 1)).sum(dim=1)
    return result.cpu().numpy()


def worker(args: argparse.Namespace, pairs: np.ndarray,
           triples: np.ndarray) -> None:
    torch.set_num_threads(1)
    engine = BatchedOpeningRollout(str(args.j_policy), "cuda",
                                   opponent=str(args.blueprint))
    j_values = np.load(args.output / "j_vs_b.npy", mmap_mode="r+")
    call_values = np.load(args.output / "call_vs_b.npy", mmap_mode="r+")
    progress_path = args.output / f"worker_{args.worker_id}.json"
    positions = range(args.worker_id, len(triples), args.workers)
    previous = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    done = int(previous.get("completed_items", 0))
    h0 = np.repeat(pairs[:, 0], args.reps).astype(np.uint8)
    h1 = np.repeat(pairs[:, 1], args.reps).astype(np.uint8)
    started = time.perf_counter()
    for item, at in enumerate(positions):
        if item < done:
            continue
        triple = tuple(map(int, triples[at]))
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, at]))
        uniforms = rng.random((len(h0), engine.n_claims), dtype=np.float32)
        value = grouped_first_rollout(engine, h0, h1, triple, uniforms)
        j_values[at] = value.reshape(len(pairs), args.reps).mean(axis=1)
        call_values[at] = p1_call_value(engine, triple, pairs)
        if (item + 1) % args.checkpoint_every == 0 or item + 1 == len(positions):
            j_values.flush()
            call_values.flush()
            write_json(progress_path, {"completed_items": item + 1,
                                       "total_items": len(positions),
                                       "last_public_index": at,
                                       "elapsed_seconds_session": time.perf_counter() - started,
                                       "status": "complete" if item + 1 == len(positions)
                                       else "running"})
            print(json.dumps({"worker": args.worker_id, "completed": item + 1,
                              "total": len(positions)}), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--j-policy", type=Path, required=True)
    ap.add_argument("--base-table", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--reps", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--worker-id", type=int)
    ap.add_argument("--checkpoint-every", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0,
                    help="Only for an isolated small smoke run; 0 means all roots")
    ap.add_argument("--seed", type=int, default=20261023)
    args = ap.parse_args()
    if args.workers < 1 or args.reps < 1 or args.checkpoint_every < 1:
        ap.error("workers, reps and checkpoint interval must be positive")
    if args.worker_id is not None and not 0 <= args.worker_id < args.workers:
        ap.error("invalid worker id")
    source_pairs = np.load(args.base_table / "hand_pairs.npy")
    source_public = np.load(args.base_table / "public_indices.npy")
    triples = np.asarray(list(combinations(range(69), 3)), dtype=np.uint8)
    if not np.array_equal(source_public, np.arange(len(triples))):
        raise ValueError("B/B source is not a complete ordered three-claim table")
    if args.limit:
        triples = triples[:args.limit]
    config = {"blueprint": str(args.blueprint), "j_policy": str(args.j_policy),
              "base_table": str(args.base_table), "reps": args.reps,
              "workers": args.workers, "histories": len(triples),
              "hand_pairs": len(source_pairs), "seed": args.seed}
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError("Existing P2 table configuration differs")
    else:
        write_json(config_path, config)
        for name in ("j_vs_b.npy", "call_vs_b.npy"):
            mm = np.lib.format.open_memmap(args.output / name, mode="w+",
                                           dtype="float16",
                                           shape=(len(triples), len(source_pairs)))
            mm.flush()
        np.save(args.output / "public_indices.npy", np.arange(len(triples)))
    if args.worker_id is not None:
        worker(args, source_pairs, triples)
        return
    processes = []
    logs = []
    started = time.perf_counter()
    try:
        for wid in range(args.workers):
            command = [sys.executable, "-u", __file__,
                       "--blueprint", str(args.blueprint), "--j-policy", str(args.j_policy),
                       "--base-table", str(args.base_table), "--output", str(args.output),
                       "--reps", str(args.reps), "--workers", str(args.workers),
                       "--worker-id", str(wid), "--checkpoint-every",
                       str(args.checkpoint_every), "--limit", str(args.limit),
                       "--seed", str(args.seed)]
            log = (args.output / f"worker_{wid}.log").open("a", encoding="utf-8")
            logs.append(log)
            processes.append(subprocess.Popen(command, cwd=ROOT, stdout=log,
                                              stderr=subprocess.STDOUT))
        while True:
            docs = [json.loads((args.output / f"worker_{wid}.json").read_text())
                    if (args.output / f"worker_{wid}.json").exists() else {}
                    for wid in range(args.workers)]
            done = sum(int(d.get("completed_items", 0)) for d in docs)
            write_json(args.output / "progress.json", {
                "stage": "p2_base_table", "status": "running",
                "completed_histories": done, "total_histories": len(triples),
                "elapsed_seconds": time.perf_counter() - started})
            codes = [p.poll() for p in processes]
            if any(code not in (None, 0) for code in codes):
                raise RuntimeError(f"P2 table worker failed: {codes}")
            if all(code == 0 for code in codes):
                if done != len(triples):
                    raise RuntimeError(f"P2 table incomplete: {done}/{len(triples)}")
                write_json(args.output / "metrics.json", config | {
                    "seconds_wall_parallel": time.perf_counter() - started})
                write_json(args.output / "progress.json", {
                    "stage": "p2_base_table", "status": "complete",
                    "completed_histories": done, "total_histories": len(triples)})
                return
            time.sleep(5)
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for log in logs:
            log.close()


if __name__ == "__main__":
    main()
