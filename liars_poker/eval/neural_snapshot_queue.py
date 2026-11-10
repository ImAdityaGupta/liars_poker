"""Evaluate published O4 snapshots off the training path.

Run with ``python -m liars_poker.eval.neural_snapshot_queue --run-dir RUN``.
Only READY snapshots are read. Small, atomic score shards are resumable; trainer
checkpoints and frozen strategy reservoirs are never loaded by this worker.
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.core import GameSpec
from liars_poker.eval.sampled_best_response import sample_scores, summarize_scores
from liars_poker.serialization import BLOBS_FILENAME, METADATA_FILENAME, load_policy


_SOLVERS = OrderedDict()


def atomic_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def fingerprint(directory: Path) -> str:
    identity=directory/'prefix_identity.json'
    if identity.exists():
        record=json.loads(identity.read_text())
        valid=True
        for name,want in record['files'].items():
            digest=hashlib.sha256()
            with (directory/name).open('rb') as stream:
                for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
            valid=valid and digest.hexdigest()==want
        if valid:return record['legacy_fingerprint']
    files = tuple((str(path.resolve()), path.stat().st_size, path.stat().st_mtime_ns)
                  for name in (METADATA_FILENAME, BLOBS_FILENAME, 'hybrid_prefix.pt')
                  if (path := directory / name).exists())
    return _fingerprint_files(files)


@lru_cache(maxsize=64)
def _fingerprint_files(files: tuple) -> str:
    digest = hashlib.sha256()
    for filename, _, _ in files:
        path = Path(filename)
        digest.update(path.name.encode())
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def score_block(directory: str, policy_hash: str, device: str, depth: int,
                seed: int, start: int, games: int, backend: str = "reference",
                trajectory_batch_size: int = 4096, inference_rows: int = 16384) -> np.ndarray:
    torch.set_num_threads(1)
    key = (directory, policy_hash, device, depth, backend, inference_rows)
    solver = _SOLVERS.get(key)
    if solver is None:
        policy, _ = load_policy(directory)
        policy.device = torch.device(device)
        for model in (policy.model_p1, policy.model_p2):
            model.to(device).eval()
        if backend == "tensor":
            if depth != 1:
                raise ValueError("Tensor evaluator implements D1 only")
            from liars_poker.eval.gpu_sampled_best_response import TensorD1Evaluator
            solver = TensorD1Evaluator(policy, inference_rows=inference_rows)
        elif backend == "reference":
            solver = BatchedLimitedBestResponse(policy, depth=depth, cache_size=20_000,
                                                max_batch_histories=128, reach_cache_size=20_000)
        else:
            raise ValueError("Unknown evaluation backend")
        _SOLVERS[key] = solver
        if len(_SOLVERS) > 2:
            _SOLVERS.popitem(last=False)
    _SOLVERS.move_to_end(key)
    if backend == "tensor":
        return solver.sample_scores(games=games, seed=seed, start_game=start,
                                    trajectory_batch_size=trajectory_batch_size)
    return sample_scores(solver, games=games, seed=seed, start_game=start)


def snapshot_jobs(run: Path) -> list[dict]:
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    expected = GameSpec.from_dict(manifest["settings"]["spec"])
    jobs = []
    for ready in (run / "snapshots").glob("*/READY.json"):
        metadata = json.loads(ready.read_text(encoding="utf-8"))
        policy = ready.parent / "average_policy"
        if manifest['settings'].get('hybrid_prefix_moves') and not (policy/'hybrid_prefix.pt').exists():
            continue  # O4 publication is not complete until its prefix is exported.
        policy_metadata = json.loads((policy / METADATA_FILENAME).read_text(encoding="utf-8"))
        actual = GameSpec.from_dict(policy_metadata["spec"])
        if actual != expected or ("spec" in metadata and GameSpec.from_dict(metadata["spec"]) != expected):
            raise ValueError(f"Published policy has the wrong ordered spec: {policy}")
        jobs.append({"snapshot": ready.parent.name, "policy": str(policy),
                     "iteration": metadata["iteration"], "spec": expected.to_dict(),
                     "training_min": metadata["measured_training_min"],
                     "cumulative_sampled_claim_edges": metadata.get("cumulative_sampled_claim_edges")})
    return sorted(jobs, key=lambda job: job["iteration"], reverse=True)


def read_scores(directory: Path) -> np.ndarray:
    chunks = []
    count = 0
    for path in sorted(directory.glob("scores_*.npz")):
        with np.load(path, allow_pickle=False) as archive:
            start = int(archive["start"])
            scores = archive["scores"]
        if start != count or scores.ndim != 2 or scores.shape[1] != 2 or not np.isfinite(scores).all():
            raise ValueError(f"Noncontiguous or invalid evaluation shard: {path}")
        chunks.append(scores)
        count += len(scores)
    return np.concatenate(chunks) if chunks else np.empty((0, 2))


def evaluate_snapshot(job: dict, output: Path, *, seed: int, depth: int,
                      games: int, device: str = "cpu", workers: int = 1, pool=None,
                      backend: str = "reference", trajectory_batch_size: int = 4096,
                      inference_rows: int = 16384) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    from liars_poker.eval.gpu_sampled_best_response import TensorD1Evaluator
    identity = {"policy_sha256": fingerprint(Path(job["policy"])), "spec": job["spec"],
                "seed": seed, "depth": depth,
                "method": TensorD1Evaluator.METHOD if backend == "tensor" else "sampled_call_leaf_v1", "device": device}
    identity_path = output / "identity.json"
    if identity_path.exists() and json.loads(identity_path.read_text(encoding="utf-8")) != identity:
        raise ValueError("Evaluation identity changed; use a separate output directory")
    atomic_json(identity_path, identity)
    previous = read_scores(output)
    start = len(previous)
    partitions = [part for part in np.array_split(np.arange(start, start + games), min(workers, games)) if len(part)]
    arguments = [(job["policy"], identity["policy_sha256"], device, depth, seed, int(part[0]), len(part),
                  backend, trajectory_batch_size, inference_rows)
                 for part in partitions]
    started = time.perf_counter()
    if pool is None:
        if workers != 1:
            raise ValueError("Parallel evaluations require a worker pool")
        blocks = [score_block(*arguments[0])]
    else:
        futures = [pool.submit(score_block, *argument) for argument in arguments]
        blocks = [future.result() for future in futures]
    scores = np.concatenate(blocks)
    final = output / f"scores_{start:012d}.npz"
    temporary = final.with_suffix(".tmp")
    with temporary.open("wb") as destination:
        np.savez_compressed(destination, start=np.int64(start), scores=scores)
    os.replace(temporary, final)
    summary = {**job, **identity, **summarize_scores(np.concatenate((previous, scores))),
               "last_block_s": time.perf_counter() - started, "updated_unix": time.time()}
    atomic_json(output / "summary.json", summary)
    return summary


def run_queue(run: Path, *, output: Path | None = None, seed: int = 17, depth: int = 1,
              games: int = 2000, block_games: int = 128, workers: int = 1,
              device: str = "cpu", watch: bool = False, poll_seconds: float = 5,
              backend: str = "reference", trajectory_batch_size: int = 4096,
              inference_rows: int = 16384) -> None:
    if min(games, block_games, workers, depth) < 1 or seed < 0 or poll_seconds <= 0:
        raise ValueError("Invalid evaluator settings")
    if device != "cpu" and workers != 1:
        raise ValueError("Use one process for GPU inference, or multiple CPU workers")
    output = output or run / "sampled_evaluation"
    output.mkdir(parents=True, exist_ok=True)
    lock = output / "worker.lock"
    with lock.open("x", encoding="utf-8") as stream:
        stream.write(str(os.getpid()))
    pool = None
    jobs = []
    try:
        pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
        while not (output / "PAUSE").exists():
            jobs = snapshot_jobs(run)
            for job in jobs:
                job["games_per_seat"] = len(read_scores(output / job["snapshot"]))
            incomplete = [job for job in jobs if job["games_per_seat"] < games]
            selected = incomplete[0] if incomplete else min(jobs, key=lambda job: (job["games_per_seat"], -job["iteration"]), default=None)
            if not incomplete and not watch:
                break
            atomic_json(output / "queue.json", {"status": "evaluating" if selected else "waiting",
                        "active": selected, "jobs": jobs, "updated_unix": time.time()})
            if selected is None:
                time.sleep(poll_seconds)
                continue
            needed = games - selected["games_per_seat"]
            count = min(block_games, needed) if needed > 0 else block_games
            result = evaluate_snapshot(selected, output / selected["snapshot"], seed=seed, depth=depth,
                                       games=count, device=device, workers=workers, pool=pool,
                                       backend=backend, trajectory_batch_size=trajectory_batch_size,
                                       inference_rows=inference_rows)
            selected["games_per_seat"] = result["games_per_seat"]
            print(f"[eval] {selected['snapshot']} games={result['games_per_seat']} "
                  f"gap={result['exploitability_estimate']:.6f} "
                  f"95%=[{result['low']}, {result['high']}]", flush=True)
        atomic_json(output / "queue.json", {"status": "paused" if (output / "PAUSE").exists() else "complete",
                    "active": None, "jobs": jobs, "updated_unix": time.time()})
    except BaseException as error:
        atomic_json(output / "queue.json", {"status": "interrupted" if isinstance(error, KeyboardInterrupt) else "error",
                    "active": None, "jobs": jobs, "error": str(error), "updated_unix": time.time()})
        raise
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        lock.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--games", type=int, default=2000)
    parser.add_argument("--block-games", type=int, default=128)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--backend", choices=("reference", "tensor"), default="reference")
    parser.add_argument("--trajectory-batch-size", type=int, default=4096)
    parser.add_argument("--inference-rows", type=int, default=16384)
    options = parser.parse_args()
    run_queue(options.run_dir, output=options.output, seed=options.seed, depth=options.depth,
              games=options.games, block_games=options.block_games, workers=options.workers,
              device=options.device, watch=options.watch, backend=options.backend,
              trajectory_batch_size=options.trajectory_batch_size, inference_rows=options.inference_rows)
