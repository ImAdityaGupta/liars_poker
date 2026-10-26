"""Paired whole-game pilot: M08+B versus guarded receding Call-horizon LP."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.serialization import load_policy
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution
from scripts.cfr69_nested_handoff import P1PrefixPolicy, expand_local_response
from scripts.evaluate_cfr69_m08_top10_b_leaf import interval
from scripts.evaluate_cfr69_nested_first import load_snapshot, sample_opening
from scripts.run_cfr69_guarded_first_response import OverlayResponder
from scripts.run_cfr69_nested_table_first import write_json
from scripts.solve_cfr69_call_horizon_lp import (
    solve_call_horizon, solve_call_horizon_cuts,
)


class RecedingCallLP:
    """One policy row per public history; prior P1 reach includes earlier solves."""

    def __init__(self, blueprint: Path, opening: np.ndarray,
                 first_response: np.ndarray, *, method: str,
                 time_limit: float, output: Path, max_roots: int,
                 cutting_plane: bool):
        self.base, self.spec = load_policy(str(blueprint))
        self.br = BatchedLimitedBestResponse(self.base, depth=1)
        self.truth = np.stack(self.br.truth)
        self.hands = self.br.hands
        self.k = len(self.truth)
        self.n = len(self.hands)
        self.prefix = P1PrefixPolicy(opening, first_response)
        pairs, weights = deal_distribution(self.spec, self.hands)
        self.deal = np.zeros((self.n, self.n), np.float64)
        self.deal[pairs[:, 0], pairs[:, 1]] = weights
        self.method = method
        self.time_limit = time_limit
        self.output = output
        self.max_roots = max_roots
        self.cutting_plane = cutting_plane
        self.records = []
        self.cache: dict[int, np.ndarray] = {}
        self.solve_seconds = 0.
        self.last_root = None
        self.opponent = None
        self.phase = None
        self.games_completed = 0
        self.games_total = 0
        saved = output / "rows.npz"
        if saved.exists():
            with np.load(saved) as data:
                for name in sorted(data.files, key=lambda s: int(s[1:]).bit_count()):
                    hid = int(name[1:])
                    public = tuple(c for c in range(self.k) if (hid >> c) & 1)
                    rows = np.asarray(data[name])
                    self.prefix.install(public, rows)
                    self.cache[hid] = rows
            records_path = output / "root_records.json"
            if records_path.exists():
                self.records = json.loads(records_path.read_text(encoding="utf-8"))

    def checkpoint(self) -> None:
        target = self.output / "rows.npz"
        tmp = self.output / "rows.tmp.npz"
        np.savez_compressed(tmp, **{f"h{hid}": row for hid, row in self.cache.items()})
        tmp.replace(target)
        write_json(self.output / "root_records.json", self.records)

    def rows(self, history: tuple[int, ...]) -> np.ndarray:
        hid = sum(1 << c for c in history)
        saved = self.cache.get(hid)
        if saved is not None:
            return saved
        if len(self.cache) >= self.max_roots:
            raise RuntimeError(f"Exceeded max-roots={self.max_roots}; last={history}")
        if len(history) < 4 or len(history) % 2:
            raise ValueError("Expected P1's third or later decision")
        chance = self.deal * self.prefix.opening[:, history[0], None]
        for index in range(2, len(history), 2):
            prior = self.prefix.rows(history[:index])
            chance = chance * prior[:, history[index] + 1, None]
        root_mass = float(chance.sum())
        if root_mass <= 0:
            raise ValueError(f"Zero P1 counterfactual reach at {history}")
        chance /= root_mass
        actions = [-1, *range(history[-1] + 1, self.k)]
        columns = [0 if a == -1 else a + 1 for a in actions]
        reference = self.br._probs(hid)[:, columns].astype(np.float64)
        reference = reference / reference.sum(axis=1, keepdims=True)
        self.last_root = history
        began = time.perf_counter()
        try:
            solver = solve_call_horizon_cuts if self.cutting_plane else solve_call_horizon
            local, details = solver(
                chance, self.truth, history[-1], reference, guarded=True,
                method=self.method, time_limit=self.time_limit)
        except Exception as exc:
            raise RuntimeError(f"Call LP failed at history {history}: {exc}") from exc
        elapsed = time.perf_counter() - began
        self.solve_seconds += elapsed
        rows = expand_local_response(history, actions, local, self.k)
        try:
            self.prefix.install(history, rows)
        except ValueError as exc:
            raise ValueError(
                f"Invalid LP rows at {history}: min={rows.min():.3g}, "
                f"sum_error={np.max(np.abs(rows.sum(axis=1)-1)):.3g}, "
                f"illegal={np.max(rows[:, 1:history[-1]+2], initial=0):.3g}, "
                f"solver={details}") from exc
        self.cache[hid] = rows
        record = {"history": history, "root_mass": root_mass, **details}
        self.records.append(record)
        if len(self.cache) % 10 == 0:
            self.checkpoint()
        self.write_progress("resolving")
        print(json.dumps({"roots_solved": len(self.cache), **record}), flush=True)
        return rows

    def write_progress(self, status: str) -> None:
        write_json(self.output / "progress.json", {
            "status": status, "opponent": self.opponent, "phase": self.phase,
            "games_completed": self.games_completed,
            "games_total": self.games_total,
            "roots_solved": len(self.cache),
            "solve_seconds": self.solve_seconds, "last_root": self.records[-1]
            if self.records else None})

    def apply(self, history: torch.Tensor, hands: torch.Tensor,
              probabilities: torch.Tensor) -> torch.Tensor:
        packed = np.packbits(history.to(torch.uint8).cpu().numpy(),
                             axis=1, bitorder="little")
        hids = [int.from_bytes(bits.tobytes(), "little") for bits in packed]
        hand_cpu = hands.cpu().numpy()
        groups: dict[int, list[int]] = {}
        for index, hid in enumerate(hids):
            groups.setdefault(hid, []).append(index)
        for hid, indices in groups.items():
            public = tuple(c for c in range(self.k) if (hid >> c) & 1)
            rows = self.rows(public)
            pick = np.asarray(indices, np.int64)
            probabilities[pick] = torch.as_tensor(rows[hand_cpu[pick]],
                                                   device=probabilities.device,
                                                   dtype=probabilities.dtype)
        return probabilities


def play(engine, hands0, hands1, claims, draws, response_rows, batch,
         resolver=None, on_batch=None):
    out = np.empty(len(hands0), np.float32)
    for start in range(0, len(out), batch):
        stop = min(start + batch, len(out))
        out[start:stop] = engine.run(
            hands0[start:stop], hands1[start:stop], claims[start:stop],
            draws[start:stop], p1_response_rows=response_rows,
            p1_late_resolver=resolver)
        if on_batch is not None:
            on_batch(stop)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--j-policy", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--games", type=int, default=128)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--seed", type=int, default=20261023)
    ap.add_argument("--method", default="highs-ds")
    ap.add_argument("--time-limit", type=float, default=180.)
    ap.add_argument("--max-roots", type=int, default=2000)
    ap.add_argument("--cutting-plane", action="store_true")
    ap.add_argument("--opponents", nargs="+", choices=("B", "J", "frozen_d1"),
                    default=("B", "J", "frozen_d1"))
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    base, spec = load_policy(str(args.blueprint))
    br = BatchedLimitedBestResponse(base, depth=1)
    n, k = len(br.hands), len(br.truth)
    opening, response_rows = load_snapshot(args.snapshot, n, k)
    first_response = np.load(args.snapshot / "response.npy")
    resolver = RecedingCallLP(args.blueprint, opening, first_response,
                              method=args.method, time_limit=args.time_limit,
                              output=args.output, max_roots=args.max_roots,
                              cutting_plane=args.cutting_plane)
    pairs, weights = deal_distribution(spec, br.hands)
    rng = np.random.default_rng(args.seed)
    dealt = pairs[rng.choice(len(pairs), size=args.games, p=weights)]
    h0, h1 = dealt[:, 0].astype(np.uint8), dealt[:, 1].astype(np.uint8)
    claims = sample_opening(opening, h0, rng.random(args.games))
    draws = rng.random((args.games, k), dtype=np.float32)
    started = time.perf_counter()
    scores = {}
    for label in args.opponents:
        resolver.opponent = label
        resolver.games_total = args.games
        resolver.games_completed = 0
        resolver.phase = "baseline"
        resolver.write_progress("playing")
        def record_batch(done: int) -> None:
            resolver.games_completed = done
            resolver.write_progress("playing")
        engine = BatchedOpeningRollout(str(args.blueprint), "cuda",
                                       opponent=str(args.j_policy) if label == "J" else None)
        if label == "frozen_d1":
            base.device = torch.device("cuda")
            base.model_p1.to(base.device)
            base.model_p2.to(base.device)
            base.eval()
            engine.responder = OverlayResponder(base, opening, response_rows,
                                                cache_size=80_000)
            engine.batch_responder = True
            engine.responder_history_batch_size = 32
        old = play(engine, h0, h1, claims, draws, response_rows, args.batch,
                   on_batch=record_batch)
        resolver.phase = "call_lp"
        resolver.games_completed = 0
        resolver.write_progress("playing")
        new = play(engine, h0, h1, claims, draws, response_rows, args.batch,
                   resolver, on_batch=record_batch)
        old_win = (1. + old.astype(np.float64)) / 2.
        new_win = (1. + new.astype(np.float64)) / 2.
        change = new_win - old_win
        scores[label] = {"M08_B_p1_win": float(old_win.mean()),
                         "M08_B_ci95": interval(old_win),
                         "call_lp_p1_win": float(new_win.mean()),
                         "call_lp_ci95": interval(new_win),
                         "paired_change": float(change.mean()),
                         "paired_change_ci95": interval(change)}
        write_json(args.output / "progress.json", {
            "status": "scored", "opponent": label,
            "roots_solved": len(resolver.cache), "scores": scores})
    result = {"games_per_opponent": args.games, "seed": args.seed,
              "opponents": args.opponents, "scores": scores,
              "roots_solved": len(resolver.cache),
              "solver_seconds": resolver.solve_seconds,
              "total_seconds": time.perf_counter() - started,
              "max_policy_tv": max((row.get("mean_tv", 0.) for row in resolver.records),
                                   default=0.)}
    resolver.checkpoint()
    write_json(args.output / "metrics.json", result)
    write_json(args.output / "progress.json", {"status": "complete", **result})
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
