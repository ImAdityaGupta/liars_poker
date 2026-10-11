#!/usr/bin/env python3
"""Paired test of a sigma-continuation leaf for the 30-claim depth-limited responder.

The precise screen's responder plans ``depth`` of its own decisions ahead. At
the horizon, when the opponent raises, it assumes it calls (the leaf rule).
Here the leaf is instead the better of two achievable options for the
responder's hand: call now, or continue by playing sigma's claims (sigma's
claim probabilities with CALL removed) with both players on sigma afterwards.
The continuation is valued per opponent hand by an expectation over sigma's
actions in both seats, dropping actions below ``cont_eps`` and falling back to
"call next" after ``cont_plies`` plies. Only leaves holding at least
``leaf_mass`` of their search node's mass get the sigma value; the rest keep
the call rule.

Leaves change only which moves the responder picks. Games are scored exactly
as in the precise screen, with the same random inputs, so each shard pairs
game for game with the stored depth-2 shard of the same policy, and the score
is still a lower bound on exploitability.

Commands:
  one     score one (policy, shard) and write an .npz with search counters
  queue   run many shards with a worker pool, then report
  report  pair finished shards with the precise depth-2 shards
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import types

import numpy as np

REPO = Path(os.environ.get("LIARS_POKER_REPO", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
sys.modules.setdefault("fcntl", types.ModuleType("fcntl"))  # imported by the precise script; unused here

from evaluate_cfr_plus_30_precise import evaluate_seat  # noqa: E402
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse  # noqa: E402
from liars_poker.infoset import CALL  # noqa: E402

RUN = Path("/root/liars_poker/artifacts/cfr_plus_30_claim_first_run/main_20261003")
OUT = Path("/root/liars_poker/artifacts/cfr_plus_30_sigma_leaf/main_20261006")


class SigmaLeafBestResponse(BatchedLimitedBestResponse):
    """Depth-limited responder whose horizon leaves can continue with sigma."""

    def __init__(self, opponent, depth: int = 2, epsilon: float = 1e-4, *,
                 leaf_mass: float = 1e-2, cont_eps: float = 0.02, cont_plies: int = 6,
                 cont_cache: int = 300_000, **kwargs):
        super().__init__(opponent, depth=depth, epsilon=epsilon, **kwargs)
        self.leaf_mass = leaf_mass
        self.cont_eps = cont_eps
        self.cont_plies = cont_plies
        self._cont: dict[tuple[int, int, int, bool], np.ndarray] = {}
        self.cont_cache = cont_cache
        self.leaf_evals = 0
        self.leaf_sigma_better = 0
        self.leaf_gain = 0.0
        self.cont_nodes = 0

    def _cont_value(self, hid: int, hand: int, seat: int, plies: int,
                    claims_only: bool = False) -> np.ndarray:
        """Responder win probability per opponent hand when both play sigma from hid."""
        key = (hid, hand, plies, claims_only)
        cached = self._cont.get(key)
        if cached is not None:
            return cached
        self.cont_nodes += 1
        if len(self._cont) >= self.cont_cache:
            self._cont.clear()  # bounded memory; entries are cheap to recompute
        last = self._last_claim(hid)
        responder_turn = (hid.bit_count() & 1) == seat
        actions = self._actions(hid)
        claims = [a for a in actions if a != CALL]
        if plies == 0 or not claims:
            value = (self._not_true[hand][:, last] if responder_turn
                     else self._true[hand][:, last])
            self._cont[key] = value
            return value
        S = self._probs(hid)
        value = np.zeros(self.n, dtype=np.float64)
        if responder_turn:
            # Sigma for the responder's own (known) hand.
            options = claims if claims_only else list(actions)
            p = np.array([S[hand, 0 if a == CALL else a + 1] for a in options], dtype=np.float64)
            if p.sum() <= 0:
                p = np.ones(len(options))
            p = p / p.sum()
            keep = p >= self.cont_eps
            keep[int(np.argmax(p))] = True
            p = np.where(keep, p, 0.0)
            p /= p.sum()
            for action, prob in zip(options, p):
                if prob == 0.0:
                    continue
                if action == CALL:
                    value += prob * self._not_true[hand][:, last]
                else:
                    value += prob * self._cont_value(hid | (1 << action), hand, seat, plies - 1)
        else:
            # Sigma for every opponent hand; drop actions no hand plays with cont_eps.
            cols = [0 if a == CALL else a + 1 for a in actions]
            P = S[:, cols].astype(np.float64)
            keep = P.max(axis=0) >= self.cont_eps
            keep[[i for i, a in enumerate(actions) if a == CALL]] = True
            P = np.where(keep[None, :], P, 0.0)
            totals = P.sum(axis=1, keepdims=True)
            P = np.where(totals > 0, P / np.where(totals > 0, totals, 1.0), 0.0)
            for i, action in enumerate(actions):
                if not keep[i]:
                    continue
                if action == CALL:
                    value += P[:, i] * self._true[hand][:, last]
                else:
                    value += P[:, i] * self._cont_value(hid | (1 << action), hand, seat, plies - 1)
        self._cont[key] = value
        return value

    def _leaf_values(self, hids: list[int], weights: np.ndarray, hand: int, seat: int,
                     node_mass: float) -> np.ndarray:
        """Leaf value for each responder-to-act history, given its opponent-hand weights."""
        out = np.empty(len(hids), dtype=np.float64)
        for i, (h, w) in enumerate(zip(hids, weights)):
            last = self._last_claim(h)
            call = float(w @ self._not_true[hand][:, last])
            if node_mass > 0 and w.sum() >= self.leaf_mass * node_mass:
                cont = float(w @ self._cont_value(h, hand, seat, self.cont_plies, claims_only=True))
                self.leaf_evals += 1
                if cont > call:
                    self.leaf_sigma_better += 1
                    self.leaf_gain += cont - call
                    call = cont
            out[i] = call
        return out

    def _next_opponent(self, hid: int, hand: int, seat: int,
                       depth: int, *, planning: bool) -> float:
        if not planning or depth > 1:
            return super()._next_opponent(hid, hand, seat, depth, planning=planning)
        reach = self._reach(hid, seat)
        S = self._probs(hid)
        actions = self._actions(hid)
        cols = np.fromiter((0 if a == CALL else a + 1 for a in actions), dtype=np.int64,
                           count=len(actions))
        bw = self.blockers[hand] * reach
        baseline = float(bw.sum())
        masses = bw @ S[:, cols]
        alive = masses > 0
        is_call = cols == 0
        pruned = alive & ~is_call & (baseline > 0) & (masses < self.epsilon * baseline)
        self.search_branches += int(alive.sum())
        self.skipped_search_branches += int(pruned.sum())
        keep = alive & ~pruned
        total = 0.0
        if is_call.any() and keep[is_call].any():
            last = self._last_claim(hid)
            total += float((bw * S[:, 0]) @ self._true[hand][:, last])
        claim_idx = np.flatnonzero(keep & ~is_call)
        if not len(claim_idx):
            return total
        hids = [hid | (1 << actions[i]) for i in claim_idx]
        weights = bw[None, :] * S[:, cols[claim_idx]].T
        return total + float(self._leaf_values(hids, weights, hand, seat, baseline).sum())

    def _plan_uncached(self, hid: int, hand: int, seat: int, depth: int) -> float:
        if depth != 1:
            return super()._plan_uncached(hid, hand, seat, depth)
        self.plan_nodes += 1
        reach = self._reach(hid, seat)
        bw = self.blockers[hand] * reach
        actions = self._actions(hid)
        best = -1.0
        claims = [a for a in actions if a != CALL]
        if CALL in actions:
            best = float(bw @ self._not_true[hand][:, self._last_claim(hid)])
        if not claims:
            return best
        A = np.asarray(claims, dtype=np.int64)
        S = np.stack([self._probs(hid | (1 << a)) for a in claims])          # (m, n, k+1)
        legal = np.zeros((len(claims), self.k + 1), dtype=bool)
        legal[:, 0] = True
        legal[:, 1:] = np.arange(self.k)[None, :] > A[:, None]
        masses = np.einsum("n,mnc->mc", bw, S)
        baseline = float(bw.sum())
        alive = (masses > 0) & legal
        pruned = alive & (baseline > 0) & (masses < self.epsilon * baseline)
        pruned[:, 0] = False
        self.search_branches += int(alive.sum())
        self.skipped_search_branches += int(pruned.sum())
        keep = alive & ~pruned
        call_value = np.einsum("n,mn,nm->m", bw, S[:, :, 0], self._true[hand][:, A])
        leaf = np.einsum("n,mnc,nc->mc", bw, S[:, :, 1:], self._not_true[hand])
        # Upgrade the heavier leaves from "call" to the better of call and sigma.
        heavy = keep[:, 1:] & (masses[:, 1:] >= self.leaf_mass * baseline)
        for m, c in zip(*np.nonzero(heavy)):
            g = hid | (1 << int(A[m])) | (1 << int(c))
            w = bw * S[m, :, c + 1]
            leaf[m, c] = self._leaf_values([g], w[None, :], hand, seat, baseline)[0]
        values = np.where(keep[:, 0], call_value, 0.0) + (leaf * keep[:, 1:]).sum(axis=1)
        return max(best, float(values.max()))


def policy_path(target: str) -> Path:
    arm, snap, kind = target.split("_")
    folder = {"o4": "average_policy", "online": "online_policy", "current": "current_policy"}[kind]
    return RUN / arm / "snapshots" / snap / folder


def variant_name(args: argparse.Namespace) -> str:
    return (f"d{args.depth}_mass{args.leaf_mass:g}_eps{args.cont_eps:g}_plies{args.cont_plies}"
            if args.leaf == "sigma" else f"d{args.depth}_call")


def one(args: argparse.Namespace) -> None:
    import torch
    from liars_poker.serialization import load_policy

    torch.set_num_threads(1)
    dst = OUT / "shards" / variant_name(args) / args.target / f"{args.shard:03d}.npz"
    if dst.exists():
        return
    started = time.perf_counter()
    policy, _ = load_policy(str(policy_path(args.target)))
    if args.device != "cpu":
        policy.model_p1.to(args.device)
        policy.model_p2.to(args.device)
        policy.device = torch.device(args.device)
    if args.leaf == "sigma":
        solver = SigmaLeafBestResponse(policy, depth=args.depth, epsilon=1e-4,
                                       leaf_mass=args.leaf_mass, cont_eps=args.cont_eps,
                                       cont_plies=args.cont_plies, cont_cache=args.cont_cache,
                                       cache_size=args.cache)
    else:
        solver = BatchedLimitedBestResponse(policy, depth=args.depth, epsilon=1e-4,
                                            cache_size=args.cache)
    seat0 = evaluate_seat(solver, 0, args.shard, args.sweeps)
    seat1 = evaluate_seat(solver, 1, args.shard, args.sweeps)
    counters = {k: getattr(solver, k, 0) for k in
                ("leaf_evals", "leaf_sigma_better", "leaf_gain", "cont_nodes", "plan_nodes",
                 "network_queries", "network_rows")}
    counters["elapsed_s"] = time.perf_counter() - started
    dst.parent.mkdir(parents=True, exist_ok=True)
    staged = dst.with_name(dst.name + ".tmp")
    with staged.open("wb") as out:
        np.savez_compressed(out, seat0=seat0, seat1=seat1, n_hands=np.int64(solver.n),
                            sweeps=np.int64(args.sweeps), shard=np.int64(args.shard),
                            counters=json.dumps(counters))
    os.replace(staged, dst)
    print(f"{args.target} {variant_name(args)} shard={args.shard} sweeps={args.sweeps} "
          f"e={seat0.mean() + seat1.mean() - 1:.6f} {json.dumps(counters)}", flush=True)


def load(path: Path):
    if not path.exists():
        return None
    with np.load(path) as arr:
        return arr["seat0"].astype(np.float64), arr["seat1"].astype(np.float64)


def report(args: argparse.Namespace) -> list[dict]:
    rows = []
    name = variant_name(args)
    for target in args.targets:
        new, base = [], []
        for shard in range(args.shards):
            d = load(OUT / "shards" / name / target / f"{shard:03d}.npz")
            b = load(RUN / "precise_evaluations" / "shards" / target / f"{shard:03d}.npz")
            if d is None or b is None or len(d[0]) != len(b[0]):
                continue
            new.append(d)
            base.append(b)
        if not new:
            continue
        row = {"target": target, "variant": name, "paired_shards": len(new),
               "sweeps": int(sum(len(x[0]) for x in new))}
        for label, idx in (("first_seat_responder", 0), ("second_seat_responder", 1)):
            a = np.concatenate([x[idx] for x in new])
            b = np.concatenate([x[idx] for x in base])
            diff = a - b
            se = float(diff.std(ddof=1) / math.sqrt(len(diff))) if len(diff) > 1 else float("nan")
            row[label] = {"new": float(a.mean()), "d2_call": float(b.mean()),
                          "gain": float(diff.mean()), "gain_ci95": [float(diff.mean() - 1.96 * se),
                                                                    float(diff.mean() + 1.96 * se)]}
        a = np.concatenate([x[0] + x[1] for x in new])
        b = np.concatenate([x[0] + x[1] for x in base])
        diff = a - b
        se = float(diff.std(ddof=1) / math.sqrt(len(diff))) if len(diff) > 1 else float("nan")
        row["exploitability"] = {"new": float(a.mean() - 1), "d2_call": float(b.mean() - 1),
                                 "gain": float(diff.mean()),
                                 "gain_ci95": [float(diff.mean() - 1.96 * se), float(diff.mean() + 1.96 * se)]}
        rows.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"summary_{name}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for r in rows:
        e = r["exploitability"]
        print(f"{r['target']:16s} shards={r['paired_shards']:2d} d2-call={e['d2_call']:.4f} new={e['new']:.4f} "
              f"gain={e['gain']:+.4f} [{e['gain_ci95'][0]:+.4f},{e['gain_ci95'][1]:+.4f}] "
              f"first-seat {r['first_seat_responder']['gain']:+.4f} "
              f"second-seat {r['second_seat_responder']['gain']:+.4f}", flush=True)
    return rows


def queue(args: argparse.Namespace) -> None:
    jobs = [(t, s) for s in range(args.shards) for t in args.targets]
    active: list[subprocess.Popen] = []
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    logs = OUT / "logs" / variant_name(args)
    logs.mkdir(parents=True, exist_ok=True)
    while jobs or active:
        active = [p for p in active if p.poll() is None]
        while jobs and len(active) < args.workers:
            target, shard = jobs.pop(0)
            if (OUT / "shards" / variant_name(args) / target / f"{shard:03d}.npz").exists():
                continue
            handle = (logs / f"{target}_{shard:03d}.log").open("a", encoding="utf-8")
            cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "one", "--target", target,
                   "--shard", str(shard), "--sweeps", str(args.sweeps), "--depth", str(args.depth),
                   "--leaf", args.leaf, "--leaf-mass", str(args.leaf_mass),
                   "--cont-eps", str(args.cont_eps), "--cont-plies", str(args.cont_plies),
                   "--device", args.device, "--cache", str(args.cache),
                   "--cont-cache", str(args.cont_cache)]
            active.append(subprocess.Popen(cmd, cwd=REPO, env=env, stdout=handle,
                                           stderr=subprocess.STDOUT))
        time.sleep(20)
    report(args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("one", "queue", "report"))
    parser.add_argument("--target", help="e.g. w2048_1440m_o4")
    parser.add_argument("--targets", nargs="+", default=["w2048_1440m_o4", "w512_1440m_o4"])
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--leaf", choices=("call", "sigma"), default="sigma")
    parser.add_argument("--leaf-mass", type=float, default=1e-2)
    parser.add_argument("--cont-eps", type=float, default=0.02)
    parser.add_argument("--cont-plies", type=int, default=6)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=30)
    parser.add_argument("--sweeps", type=int, default=58)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cache", type=int, default=100_000,
                        help="opponent histories cached per worker (about 4.3 KB each at 30 claims)")
    parser.add_argument("--cont-cache", type=int, default=300_000,
                        help="continuation values cached per worker before the cache is cleared")
    args = parser.parse_args()
    if args.command == "one":
        one(args)
    elif args.command == "queue":
        queue(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
