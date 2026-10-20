#!/usr/bin/env python3
"""Continuously evaluate ready 69-claim O4 policies against saved opponents."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from liars_poker.serialization import load_policy
from scripts.play_policies_head_to_head import game_tables, p1_win_prob


WORKER_OPPONENTS = {}
WORKER_CANDIDATES = {}
WORKER_TABLES = None
WORKER_SPEC = None


def utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, value: dict) -> None:
    staged = path.with_name(path.name + ".tmp")
    staged.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(staged, path)


def replicate_seed(base: int, opponent: str, replicate: int, seat: str) -> int:
    key = f"{base}:{opponent}:{replicate}:{seat}".encode("utf-8")
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "little")


def initialize_worker(opponents: dict[str, str], threads: int) -> None:
    global WORKER_TABLES, WORKER_SPEC
    torch.set_num_threads(threads)
    for name, directory in opponents.items():
        policy, spec = load_policy(directory)
        policy.eval()
        if policy.encoder.claim_probability_features:
            raise ValueError(f"Unsupported claim-probability inputs: {name}")
        WORKER_OPPONENTS[name] = policy
        if WORKER_TABLES is None:
            WORKER_TABLES = game_tables(spec)
            WORKER_SPEC = spec
        elif spec != WORKER_SPEC:
            raise ValueError("Opponent specs differ")


def evaluate_batch(policy_dir: str, opponent: str, start: int,
                   count: int, seed: int) -> list[dict]:
    path = Path(policy_dir)
    signature = (path.stat().st_mtime_ns, str(path))
    if signature not in WORKER_CANDIDATES:
        policy, spec = load_policy(path)
        if spec != WORKER_SPEC:
            raise ValueError(f"Policy spec differs from opponent: {path}")
        if policy.encoder.claim_probability_features:
            raise ValueError(f"Unsupported claim-probability inputs: {path}")
        policy.eval()
        WORKER_CANDIDATES.clear()
        WORKER_CANDIDATES[signature] = policy
    candidate = WORKER_CANDIDATES[signature]
    reference = WORKER_OPPONENTS[opponent]
    tables = WORKER_TABLES
    rows = []
    for replicate in range(start, start + count):
        first = float(p1_win_prob(candidate, reference, tables, 1,
                                   replicate_seed(seed, opponent, replicate, "first"))[0])
        second = 1.0 - float(p1_win_prob(reference, candidate, tables, 1,
                                          replicate_seed(seed, opponent, replicate, "second"))[0])
        rows.append({"replicate": replicate, "first": first,
                     "second": second, "score": 0.5 * (first + second)})
    return rows


def read_result_rows(path: Path) -> dict[int, dict]:
    rows = {}
    try:
        with path.open(encoding="utf-8") as source:
            for line in source:
                try:
                    row = json.loads(line)
                    rows[int(row["replicate"])] = row
                except (ValueError, KeyError, TypeError):
                    continue
    except FileNotFoundError:
        pass
    return rows


def result_path(root: Path, arm: str, snapshot: str, opponent: str) -> Path:
    return root / "results" / arm / snapshot / f"{opponent}.jsonl"


def candidates(root: Path) -> list[dict]:
    found = []
    for ready in (root / "incoming").glob("*/*/READY.json"):
        if ready.parent.name[-1:] not in ("m", "i") or not ready.parent.name[:-1].isdigit():
            continue
        policy = ready.parent / "average_policy"
        if not (policy / "metadata.json").is_file():
            continue
        try:
            metadata = json.loads(ready.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        found.append({"arm": ready.parent.parent.name, "snapshot": ready.parent.name,
                      "policy": str(policy), "metadata": metadata})
    return found


def desired_replicates(snapshot: str) -> int:
    try:
        minute = int(snapshot.removesuffix("m"))
    except ValueError:
        return 20
    return 10 if minute <= 20 else 20


def select_jobs(root: Path, opponents: dict[str, str], active: set[tuple],
                failed: set[tuple], batch_size: int) -> list[dict]:
    available = candidates(root)
    latest = {}
    for item in available:
        latest[item["arm"]] = max(latest.get(item["arm"], ""), item["snapshot"])
    jobs = []
    for item in available:
        for opponent in opponents:
            if opponent == "H" and not (
                root / "heldout" / item["arm"] / item["snapshot"]
            ).exists():
                continue
            key = (item["arm"], item["snapshot"], opponent)
            if key in active or key in failed:
                continue
            seen = read_result_rows(result_path(root, *key))
            replicate = 0
            while replicate in seen:
                replicate += 1
            required = desired_replicates(item["snapshot"])
            if replicate < required:
                tier = 0
            elif item["snapshot"] == latest[item["arm"]] and replicate < 2 * required:
                tier = 1
            else:
                tier = 2
            jobs.append({**item, "opponent": opponent, "start": replicate,
                         "count": batch_size if tier == 2 else min(batch_size, (2 if tier else 1) * required - replicate),
                         "tier": tier, "key": key})
    jobs.sort(key=lambda item: (item["tier"],
                                item["start"] if item["tier"] == 2 else 0,
                                -int(item["snapshot"].removesuffix("m"))
                                if item["snapshot"].removesuffix("m").isdigit() else 0,
                                item["arm"], item["opponent"]))
    return jobs


def append_batch(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as target:
        for row in rows:
            target.write(json.dumps(row) + "\n")
        target.flush()
        os.fsync(target.fileno())


def serve(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    opponents = dict(part.split("=", 1) for part in args.opponent)
    for name, path in opponents.items():
        if not Path(path).is_dir():
            raise FileNotFoundError(f"Opponent {name}: {path}")
    if "J" not in opponents or "S" not in opponents:
        raise ValueError("J and S opponents are required")
    active = {}
    failed = set()
    completed_batches = 0
    errors = {}
    launched_utc = utc()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker,
                             initargs=(opponents, args.threads_per_worker)) as pool:
        while True:
            paused = (root / "PAUSE_EVALUATOR").exists()
            if not paused and (not args.max_batches or completed_batches + len(active) < args.max_batches):
                jobs = select_jobs(root, opponents,
                                   {job["key"] for job in active.values()}, failed,
                                   args.batch_size)
                for job in jobs[:max(0, args.workers - len(active))]:
                    if args.max_batches and completed_batches + len(active) >= args.max_batches:
                        break
                    future = pool.submit(evaluate_batch, job["policy"], job["opponent"],
                                         job["start"], job["count"], args.seed)
                    active[future] = job
            atomic_json(root / "evaluator_state.json", {
                "status": "pausing" if paused else "running", "started_utc": launched_utc,
                "updated_utc": utc(), "active": [
                    {name: job[name] for name in ("arm", "snapshot", "opponent", "start", "count")}
                    for job in active.values()
                ], "completed_batches": completed_batches, "errors": errors,
                "queued_candidates": len(candidates(root)),
            })
            if not active:
                if paused or (args.max_batches and completed_batches >= args.max_batches):
                    break
                time.sleep(args.poll_seconds)
                continue
            done, _ = wait(active, timeout=args.poll_seconds, return_when=FIRST_COMPLETED)
            for future in done:
                job = active.pop(future)
                try:
                    rows = future.result()
                    append_batch(result_path(root, *job["key"]), rows)
                    completed_batches += 1
                    print(f"[match] {job['arm']} {job['snapshot']} vs {job['opponent']} "
                          f"reps {job['start']}..{job['start']+len(rows)-1}", flush=True)
                except Exception as exc:
                    failed.add(job["key"])
                    errors["/".join(job["key"])] = str(exc)
                    print(f"[match-error] {job['key']}: {exc}", file=sys.stderr, flush=True)
    atomic_json(root / "evaluator_state.json", {
        "status": "paused" if (root / "PAUSE_EVALUATOR").exists() else "target_reached",
        "started_utc": launched_utc, "updated_utc": utc(), "active": [],
        "completed_batches": completed_batches, "errors": errors,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--opponent", action="append", required=True,
                        help="LABEL=/absolute/path; provide J and S, optionally H")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--threads-per-worker", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--poll-seconds", type=float, default=5)
    parser.add_argument("--seed", type=int, default=20261013)
    parser.add_argument("--max-batches", type=int, default=0)
    args = parser.parse_args()
    if min(args.workers, args.threads_per_worker, args.batch_size, args.poll_seconds) <= 0:
        parser.error("Worker, thread, batch and poll settings must be positive")
    if any("=" not in part for part in args.opponent):
        parser.error("Opponents must have LABEL=/absolute/path syntax")
    serve(args)


if __name__ == "__main__":
    main()
