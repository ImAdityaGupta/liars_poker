from __future__ import annotations

import argparse
import hashlib
import json
import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from liars_poker.algo.br_exact_streaming import StreamingExactBestResponse
from liars_poker.policies.neural import NeuralPolicy
from liars_poker.policies.tabular_dense import DenseTabularPolicy
from liars_poker.serialization import load_policy


def policy_digest(path: Path) -> str:
    digest = hashlib.sha256()
    for name in ("metadata.json", "blobs.npz"):
        with (path / name).open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest()


def load_solver(policy_dir: Path, device: str, batch_histories: int) -> StreamingExactBestResponse:
    policy, _ = load_policy(str(policy_dir))
    if isinstance(policy, NeuralPolicy):
        policy.device = torch.device(device)
        policy.model_p1.to(policy.device)
        policy.model_p2.to(policy.device)
    elif not isinstance(policy, DenseTabularPolicy):
        raise TypeError("Unsupported policy type for exact BR")
    return StreamingExactBestResponse(policy, batch_histories=batch_histories)


def top_state(solver: StreamingExactBestResponse, seat: int, cut_claim: int):
    count = 1 << cut_claim
    hids = np.arange(count, dtype=np.int64)
    opponent_indexes = np.asarray(
        [hid for hid in range(count) if hid.bit_count() % 2 != seat], dtype=np.int64
    )
    probabilities = solver.probabilities(opponent_indexes, 1 - seat)
    opponent_positions = np.full(count, -1, dtype=np.int64)
    opponent_positions[opponent_indexes] = np.arange(len(opponent_indexes))
    reaches = np.empty((count, solver.hand_count), dtype=np.float64)
    reaches[0] = 1.0
    for hid in range(1, count):
        claim = hid.bit_length() - 1
        parent = hid ^ (1 << claim)
        if opponent_positions[parent] >= 0:
            reaches[hid] = reaches[parent] * probabilities[opponent_positions[parent], :, claim + 1]
        else:
            reaches[hid] = reaches[parent]
    return reaches, probabilities, opponent_positions


def result_paths(output_dir: Path) -> tuple[Path, Path, Path]:
    return output_dir / "wins.npy", output_dir / "mass.npy", output_dir / "done.npy"


def prepare(args: argparse.Namespace, solver: StreamingExactBestResponse) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "manifest.json"
    if manifest_path.exists():
        raise FileExistsError(f"Existing run at {args.output_dir}")
    cut_claim = solver.claim_count - args.max_suffix_claims - 1
    if cut_claim < 0:
        raise ValueError("max_suffix_claims must be smaller than the claim count")
    shape = (2, 1 << cut_claim, solver.claim_count - cut_claim, solver.hand_count)
    for path, array_shape, dtype in zip(
        result_paths(args.output_dir), (shape, shape, shape[:3]), ("float64", "float64", "uint8")
    ):
        array = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=array_shape)
        array[:] = 0
        array.flush()
    manifest = {
        "policy_dir": str(args.policy_dir.resolve()),
        "policy_sha256": policy_digest(args.policy_dir),
        "spec": solver.spec.to_json(),
        "claim_count": solver.claim_count,
        "hand_count": solver.hand_count,
        "max_suffix_claims": args.max_suffix_claims,
        "cut_claim": cut_claim,
        "shape": shape,
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    temporary = manifest_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary.replace(manifest_path)
    print(json.dumps(manifest, indent=2), flush=True)


def read_manifest(args: argparse.Namespace, solver: StreamingExactBestResponse) -> dict:
    manifest = json.loads((args.output_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["policy_sha256"] != policy_digest(args.policy_dir):
        raise ValueError("Policy hash differs from prepared run")
    if manifest["spec"] != solver.spec.to_json():
        raise ValueError("Policy spec differs from prepared run")
    if manifest["max_suffix_claims"] != args.max_suffix_claims:
        raise ValueError("Suffix limit differs from prepared run")
    return manifest


def task_reach(
    reaches: np.ndarray, probabilities: np.ndarray, opponent_positions: np.ndarray,
    parent: int, claim: int,
) -> np.ndarray:
    if opponent_positions[parent] >= 0:
        return reaches[parent] * probabilities[opponent_positions[parent], :, claim + 1]
    return reaches[parent]


def worker(args: argparse.Namespace, solver: StreamingExactBestResponse, manifest: dict) -> None:
    if args.worker_index < 0 or args.worker_index >= args.workers:
        raise ValueError("Invalid worker index")
    cut_claim = manifest["cut_claim"]
    boundary_count = solver.claim_count - cut_claim
    wins_path, mass_path, done_path = result_paths(args.output_dir)
    wins = np.load(wins_path, mmap_mode="r+")
    mass = np.load(mass_path, mmap_mode="r+")
    done = np.load(done_path, mmap_mode="r+")
    reaches, probabilities, positions = top_state(solver, args.seat, cut_claim)
    completed = 0
    visited = 0
    pending: list[tuple[int, int]] = []
    log_path = args.output_dir / f"worker_seat{args.seat}_{args.worker_index}.jsonl"
    started = time.perf_counter()
    last_log = started
    pause_path = args.output_dir / "PAUSE"
    stop = False

    def request_stop(_signal, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    def flush_pending() -> None:
        wins.flush()
        mass.flush()
        for parent, boundary_index in pending:
            done[args.seat, parent, boundary_index] = 1
        done.flush()
        pending.clear()

    for parent in range(1 << cut_claim):
        legal = solver.raise_actions[parent.bit_length()]
        for claim in legal:
            if claim < cut_claim:
                continue
            boundary_index = claim - cut_claim
            task_index = boundary_index * (1 << cut_claim) + parent
            if task_index % args.workers != args.worker_index:
                continue
            if done[args.seat, parent, boundary_index]:
                continue
            prefix = parent | (1 << claim)
            reach = task_reach(reaches, probabilities, positions, parent, claim)
            result = solver.solve_subtree(
                prefix, reach, args.seat, max_suffix_claims=args.max_suffix_claims
            )
            wins[args.seat, parent, boundary_index] = result.weighted_wins
            mass[args.seat, parent, boundary_index] = result.mass
            pending.append((parent, boundary_index))
            completed += 1
            visited += result.histories
            if len(pending) >= 8:
                flush_pending()
            now = time.perf_counter()
            if now - last_log >= 60:
                record = {
                    "utc": datetime.now(timezone.utc).isoformat(),
                    "seat": args.seat, "worker": args.worker_index,
                    "completed_tasks": completed, "histories": visited,
                    "elapsed_s": now - started,
                    "histories_per_s": visited / (now - started),
                }
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record) + "\n")
                print(json.dumps(record), flush=True)
                last_log = now
            if stop or pause_path.exists():
                flush_pending()
                print(f"Stopped at {completed} tasks; progress is resumable", flush=True)
                return
    if pending:
        flush_pending()
    print(f"Completed seat {args.seat} worker {args.worker_index}: {completed} tasks, {visited} histories", flush=True)


def finalize(args: argparse.Namespace, solver: StreamingExactBestResponse, manifest: dict) -> None:
    cut_claim = manifest["cut_claim"]
    top_count = 1 << cut_claim
    wins_path, mass_path, done_path = result_paths(args.output_dir)
    boundary_wins = np.load(wins_path, mmap_mode="r")
    boundary_mass = np.load(mass_path, mmap_mode="r")
    done = np.load(done_path, mmap_mode="r")
    scores = []
    for seat in (0, 1):
        reaches, probabilities, positions = top_state(solver, seat, cut_claim)
        top_wins = np.zeros_like(reaches)
        top_mass = np.zeros_like(reaches)
        for parent in range(top_count - 1, -1, -1):
            last_claim = parent.bit_length() - 1
            own_turn = positions[parent] < 0
            if last_claim >= 0:
                terminals = solver.terminal_branches(
                    last_claim, reaches[parent], own_turn=own_turn,
                    policy_row=None if own_turn else probabilities[positions[parent]])
                call_wins, call_mass = terminals[0]
            if own_turn:
                if last_claim >= 0:
                    best_wins = call_wins
                    best_mass = call_mass
                    best_value = np.divide(
                        best_wins, best_mass,
                        out=np.full(solver.hand_count, -np.inf), where=best_mass > 0,
                    )
                else:
                    best_wins = np.zeros(solver.hand_count)
                    best_mass = np.zeros(solver.hand_count)
                    best_value = np.full(solver.hand_count, -np.inf)
            else:
                if last_claim >= 0:
                    top_wins[parent] = sum(branch[0] for branch in terminals)
                    top_mass[parent] = sum(branch[1] for branch in terminals)
            if own_turn and last_claim >= 0:
                for terminal_wins, terminal_mass in terminals[1:]:
                    terminal_value = np.divide(
                        terminal_wins, terminal_mass,
                        out=np.full(solver.hand_count, -np.inf), where=terminal_mass > 0)
                    improved = terminal_value > best_value
                    best_value = np.where(improved, terminal_value, best_value)
                    best_wins = np.where(improved, terminal_wins, best_wins)
                    best_mass = np.where(improved, terminal_mass, best_mass)
            for claim in solver.raise_actions[last_claim + 1]:
                if claim < cut_claim:
                    child_wins = top_wins[parent | (1 << claim)]
                    child_mass = top_mass[parent | (1 << claim)]
                else:
                    boundary_index = claim - cut_claim
                    if not done[seat, parent, boundary_index]:
                        raise RuntimeError(f"Missing seat {seat} task {parent}:{claim}")
                    child_wins = boundary_wins[seat, parent, boundary_index]
                    child_mass = boundary_mass[seat, parent, boundary_index]
                if own_turn:
                    child_value = np.divide(
                        child_wins, child_mass,
                        out=np.full(solver.hand_count, -np.inf), where=child_mass > 0,
                    )
                    improved = child_value > best_value
                    best_value = np.where(improved, child_value, best_value)
                    best_wins = np.where(improved, child_wins, best_wins)
                    best_mass = np.where(improved, child_mass, best_mass)
                else:
                    top_wins[parent] += child_wins
                    top_mass[parent] += child_mass
            if own_turn:
                top_wins[parent] = best_wins
                top_mass[parent] = best_mass
        per_hand = np.divide(
            top_wins[0], top_mass[0],
            out=np.zeros(solver.hand_count), where=top_mass[0] > 0,
        )
        scores.append(float(solver.hand_weights @ per_hand / solver.hand_weights.sum()))
    summary = {
        "p_first": scores[0], "p_second": scores[1],
        "exploitability": sum(scores) - 1,
        "policy_sha256": manifest["policy_sha256"],
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    staged = args.output_dir / "summary.tmp"
    staged.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    staged.replace(args.output_dir / "summary.json")
    print(json.dumps(summary, indent=2), flush=True)


def status(args: argparse.Namespace, solver: StreamingExactBestResponse, manifest: dict) -> None:
    cut_claim = manifest["cut_claim"]
    done = np.load(result_paths(args.output_dir)[2], mmap_mode="r")
    seats = []
    for seat in (0, 1):
        total_tasks = 0
        completed_tasks = 0
        total_histories = 1 << cut_claim
        completed_histories = 0
        for parent in range(1 << cut_claim):
            for claim in solver.raise_actions[parent.bit_length()]:
                if claim < cut_claim:
                    continue
                histories = 1 << (solver.claim_count - claim - 1)
                total_tasks += 1
                total_histories += histories
                if done[seat, parent, claim - cut_claim]:
                    completed_tasks += 1
                    completed_histories += histories
        if completed_tasks == total_tasks:
            completed_histories += 1 << cut_claim
        seats.append({
            "seat": seat,
            "tasks_done": completed_tasks,
            "tasks_total": total_tasks,
            "histories_done": completed_histories,
            "histories_total": total_histories,
            "fraction": completed_histories / total_histories,
        })
    print(json.dumps({"seats": seats}, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("prepare", "worker", "finalize", "status"))
    parser.add_argument("--policy-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-suffix-claims", type=int, default=20)
    parser.add_argument("--batch-histories", type=int, default=128)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seat", type=int, choices=(0, 1), default=0)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    solver = load_solver(args.policy_dir, args.device, args.batch_histories)
    if args.command == "prepare":
        prepare(args, solver)
    else:
        manifest = read_manifest(args, solver)
        if args.command == "worker":
            worker(args, solver, manifest)
        elif args.command == "finalize":
            finalize(args, solver, manifest)
        else:
            status(args, solver, manifest)


if __name__ == "__main__":
    main()
