"""Build and evaluate a sampled B-continuation P2 attacker against fixed P1.

The value pass averages over the exact P1-hand posterior at each P2 infoset.
After a candidate P2 raise, P1 follows the chosen composite target and P2
follows B. Complete-game continuations bank CALL probability and sample only
continuing claims. The resulting table is a playable P2 policy with B fallback.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.infoset import CALL
from liars_poker.serialization import load_policy
from scripts import run_cfr69_guarded_first_response as runner
from scripts.benchmark_cfr69_opening_rollouts import deal_distribution
from scripts.run_cfr69_panel_extension_first_only import response_rows


def save_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    temp.replace(path)


def event(out: Path, kind: str, **fields: object) -> None:
    row = {"utc": datetime.now(timezone.utc).isoformat(), "event": kind, **fields}
    with (out / "progress.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


class Context:
    def __init__(self, target: str, device: str):
        base, self.spec = load_policy(str(runner.B_PATH))
        base.device = torch.device(device)
        base.model_p1.to(base.device)
        base.model_p2.to(base.device)
        base.eval()
        self.base = base
        self.target = target
        self.device = device
        self.b = BatchedLimitedBestResponse(base, depth=1, cache_size=100_000,
                                            max_batch_histories=128)
        self.opening = (np.load(runner.P22_PATH).astype(np.float32)
                        if target != "pure_b" else None)
        self.rows: dict[int, np.ndarray] = {}
        if target in ("guarded100", "guarded200", "unguarded100", "range_mix"):
            panel = json.loads(runner.PANEL_PATH.read_text(encoding="utf-8"))
            count = 100 if target in ("guarded100", "unguarded100") else 200
            roots = [(int(x["c"]), int(x["r"])) for x in
                     panel["panels"][str(count)]["roots"]]
            if target == "guarded100":
                self.rows.update(response_rows(
                    Path("artifacts/cfr69_guard_objective_20261020_full"),
                    roots, self.b.k))
            elif target == "guarded200":
                self.rows.update(response_rows(
                    Path("artifacts/cfr69_guard_objective_20261020_full"),
                    roots[:100], self.b.k))
                self.rows.update(response_rows(
                    Path("artifacts/cfr69_panel200_first_only_20261021"),
                    roots[100:], self.b.k))
            elif target == "unguarded100":
                root = Path("artifacts/cfr69_guard_compare_solve_20261020")
                for c, r in roots:
                    policy = np.load(root / "roots" / f"c{c:02d}_r{r:02d}" /
                                     "policy_unguarded.npy")
                    hid, row = runner.make_response_rows(
                        (c, r), runner.action_list(r, self.b.k), policy)
                    self.rows[hid] = row
            else:
                root = Path("artifacts/cfr69_range_mixture_guarded_20261021")
                for c, r in roots:
                    policy = np.load(root / "roots" / f"c{c:02d}_r{r:02d}" /
                                     "policy_range_mix.npy")
                    hid, row = runner.make_response_rows(
                        (c, r), runner.action_list(r, self.b.k), policy)
                    self.rows[hid] = row
        self.p1 = runner.OverlayResponder(base, self.opening, self.rows,
                                          cache_size=100_000,
                                          max_batch_histories=128)
        self.p2_j = None
        self.p2_d1 = None
        self.pairs, self.pair_prob = deal_distribution(self.spec, self.b.hands)

    def j(self):
        if self.p2_j is None:
            policy, spec = load_policy(str(runner.J_PATH))
            if spec != self.spec:
                raise ValueError("J game spec differs")
            policy.device = torch.device(self.device)
            policy.model_p2.to(policy.device)
            policy.eval()
            self.p2_j = BatchedLimitedBestResponse(policy, depth=1,
                                                    cache_size=100_000,
                                                    max_batch_histories=128)
        return self.p2_j

    def d1(self):
        if self.p2_d1 is None:
            self.p2_d1 = runner.OverlayResponder(
                self.base, self.opening, self.rows, cache_size=100_000,
                max_batch_histories=128)
        return self.p2_d1

    def posterior(self, hid: int, p2_hand: int) -> np.ndarray:
        weight = self.p1.blockers[p2_hand] * self.p1._reach(hid, 1)
        total = weight.sum()
        if total <= 0:
            raise ValueError(f"P2 infoset has zero P1 reach: {(hid, p2_hand)}")
        return weight / total


def _row_actions(source: BatchedLimitedBestResponse, histories: np.ndarray,
                 hands: np.ndarray) -> np.ndarray:
    unique = list(dict.fromkeys(int(x) for x in histories))
    source._fetch(unique)
    groups: dict[int, list[int]] = {}
    for i, hid in enumerate(histories):
        groups.setdefault(int(hid), []).append(i)
    rows = np.empty((len(histories), source.k + 1), dtype=np.float32)
    for hid, indices in groups.items():
        ix = np.asarray(indices, dtype=np.int64)
        rows[ix] = source._probs(hid)[hands[ix]]
    return rows


def continuation(ctx: Context, histories: np.ndarray, h0: np.ndarray,
                 h1: np.ndarray, uniforms: np.ndarray) -> np.ndarray:
    """P2 payoff after a forced raise, with P2=B and P1=composite target."""
    n = len(histories)
    result = np.zeros(n, dtype=np.float64)
    mass = np.ones(n, dtype=np.float64)
    active = np.arange(n)
    hids = np.asarray(histories, dtype=object)
    last = np.asarray([int(h).bit_length() - 1 for h in hids], dtype=np.int16)
    for _ in range(ctx.b.k):
        if not len(active):
            break
        actor = int(hids[0]).bit_count() & 1
        if any((int(h).bit_count() & 1) != actor for h in hids):
            raise ValueError("Continuation batch mixes acting seats")
        source = ctx.b if actor else ctx.p1
        rows = _row_actions(source, hids, h1[active] if actor else h0[active])
        call = rows[:, 0].astype(np.float64)
        forced = last == ctx.b.k - 1
        call[forced] = 1.0
        truth = np.asarray([ctx.b.truth[int(c)][int(x), int(y)]
                            for c, x, y in zip(last, h0[active], h1[active])])
        # P2 wins by calling a false P1 claim or having P1 call a true P2 claim.
        payoff = np.where(truth, -1.0 if actor else 1.0,
                          1.0 if actor else -1.0)
        result[active] += mass * call * payoff
        mass *= 1.0 - call
        keep = (mass > 1e-12) & ~forced
        if not keep.any():
            break
        row = rows[keep, 1:]
        threshold = uniforms[active[keep], int(hids[0]).bit_count()] * row.sum(axis=1)
        claims = (np.cumsum(row, axis=1) <= threshold[:, None]).sum(axis=1)
        claims = np.minimum(claims, ctx.b.k - 1)
        hids = np.asarray([int(h) | (1 << int(c)) for h, c in
                           zip(hids[keep], claims)], dtype=object)
        last = claims.astype(np.int16)
        active = active[keep]
        mass = mass[keep]
    return result


def collect_games(ctx: Context, count: int, seed: int, mode: str,
                  attacker: dict[tuple[int, int], int] | None = None):
    rng = np.random.default_rng(seed)
    picked = ctx.pairs[rng.choice(len(ctx.pairs), size=count, p=ctx.pair_prob)]
    h0, h1 = picked[:, 0].astype(np.int16), picked[:, 1].astype(np.int16)
    opener = _row_actions(ctx.p1, np.zeros(count, dtype=object), h0)[:, 1:]
    draw = rng.random(count)
    claim = (np.cumsum(opener, axis=1) <= draw[:, None]).sum(axis=1)
    uniforms = rng.random((count, ctx.b.k + 1))
    hids = np.asarray([1 << int(x) for x in claim], dtype=object)
    active = np.arange(count)
    payoff = np.zeros(count, dtype=np.int8)
    visits: Counter[tuple[int, int]] = Counter()
    covered = changed = 0
    for _ in range(ctx.b.k):
        if not len(active):
            break
        actor = int(hids[0]).bit_count() & 1
        if any((int(h).bit_count() & 1) != actor for h in hids):
            raise ValueError("Game batch mixes acting seats")
        if actor:
            for hid, hand in zip(hids, h1[active]):
                visits[(int(hid), int(hand))] += 1
        if actor and mode == "D1":
            actions = ctx.d1().depth_one_choices_many(hids, h1[active], 1,
                                                       history_batch_size=32)
        else:
            source = ctx.p1 if not actor else (ctx.j() if mode == "J" else ctx.b)
            rows = _row_actions(source, hids, h0[active] if not actor else h1[active])
            draws = uniforms[active, int(hids[0]).bit_count()]
            actions = (np.cumsum(rows, axis=1) <= draws[:, None]).sum(axis=1) - 1
            actions = np.where(actions < 0, CALL, actions)
        if actor and attacker:
            for i, (hid, hand) in enumerate(zip(hids, h1[active])):
                saved = attacker.get((int(hid), int(hand)))
                if saved is not None:
                    covered += 1
                    changed += int(saved != actions[i])
                    actions[i] = saved
        last = np.asarray([int(h).bit_length() - 1 for h in hids])
        forced = last == ctx.b.k - 1
        call = (actions == CALL) | forced
        done = active[call]
        truth = np.asarray([ctx.b.truth[int(c)][int(x), int(y)]
                            for c, x, y in zip(last[call], h0[done], h1[done])])
        payoff[done] = np.where(truth, -1 if actor else 1,
                                1 if actor else -1)
        keep = ~call
        hids = np.asarray([int(h) | (1 << int(a)) for h, a in
                           zip(hids[keep], actions[keep])], dtype=object)
        active = active[keep]
    if (payoff == 0).any():
        raise AssertionError("Unfinished game")
    return visits, payoff, {"covered_decisions": covered,
                            "changed_decisions": changed,
                            "total_p2_decisions": sum(visits.values())}


def choose_infosets(visits: Counter, limit: int) -> list[tuple[int, int]]:
    first = sorted(((key, n) for key, n in visits.items()
                    if key[0].bit_count() == 1), key=lambda x: -x[1])
    later = sorted(((key, n) for key, n in visits.items()
                    if key[0].bit_count() > 1), key=lambda x: -x[1])
    first_budget = min(len(first), limit // 2)
    chosen = [key for key, _ in first[:first_budget]]
    chosen += [key for key, _ in later[:limit - len(chosen)]]
    if len(chosen) < limit:
        chosen += [key for key, _ in first[first_budget:limit - len(chosen) + first_budget]]
    return chosen


def value_panel(ctx: Context, infosets: list[tuple[int, int]], draws: int,
                seed: int, out: Path, z: float) -> dict[tuple[int, int], int]:
    rng = np.random.default_rng(seed)
    attacker = {}
    target = out / "values.jsonl"
    started = time.perf_counter()
    with target.open("w", encoding="utf-8") as handle:
        for index, (hid, hand) in enumerate(infosets):
            posterior = ctx.posterior(hid, hand)
            p1_hands = rng.choice(ctx.b.n, size=draws, p=posterior)
            actions = ctx.b._actions(hid)
            values = np.empty((draws, len(actions)), dtype=np.float64)
            if CALL in actions:
                last = hid.bit_length() - 1
                values[:, actions.index(CALL)] = float(np.dot(
                    posterior, np.where(ctx.b.truth[last][:, hand], -1.0, 1.0)))
            raised = [j for j, a in enumerate(actions) if a != CALL]
            if raised:
                start_hids = np.asarray([hid | (1 << actions[j]) for j in raised
                                         for _ in range(draws)], dtype=object)
                h0 = np.tile(p1_hands, len(raised)).astype(np.int16)
                h1 = np.full(len(h0), hand, dtype=np.int16)
                # Identical random streams across actions reduce difference variance.
                common = rng.random((draws, ctx.b.k + 1), dtype=np.float32)
                uniforms = np.tile(common, (len(raised), 1))
                returned = continuation(ctx, start_hids, h0, h1, uniforms)
                for j, samples in zip(raised, returned.reshape(len(raised), draws)):
                    values[:, j] = samples
            b_row = ctx.b._probs(hid)[hand]
            b_weights = np.asarray([b_row[0 if a == CALL else a + 1]
                                    for a in actions], dtype=np.float64)
            baseline_draw = values @ b_weights
            means = values.mean(axis=0)
            best = int(np.argmax(means))
            diff = values[:, best] - baseline_draw
            se = float(diff.std(ddof=1) / np.sqrt(draws)) if draws > 1 else float("inf")
            apply = bool(float(diff.mean()) > z * se)
            if apply:
                attacker[(hid, hand)] = int(actions[best])
            record = {"history": str(hid), "p2_hand": hand, "actions": list(actions),
                      "q_p2": means.tolist(), "q_se": (values.std(axis=0, ddof=1) /
                      np.sqrt(draws)).tolist() if draws > 1 else None,
                      "b_value": float(baseline_draw.mean()),
                      "best_advantage": float(diff.mean()), "advantage_se": se,
                      "chosen": int(actions[best]) if apply else None,
                      "draws": draws}
            handle.write(json.dumps(record) + "\n")
            if (index + 1) % 32 == 0 or index + 1 == len(infosets):
                handle.flush()
                event(out, "value_progress", completed=index + 1,
                      total=len(infosets), elapsed_seconds=round(time.perf_counter()-started, 2),
                      changed_rows=len(attacker),
                      p1_network_rows=ctx.p1.network_rows,
                      b_network_rows=ctx.b.network_rows)
    return attacker


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=["unguarded100", "guarded100", "guarded200", "range_mix",
                                             "p22_b", "pure_b"],
                        default="unguarded100")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--rollin-games", type=int, default=3000)
    parser.add_argument("--rollin", nargs="+", choices=["B", "J", "D1"],
                        default=["B", "J"])
    parser.add_argument("--infosets", type=int, default=512)
    parser.add_argument("--draws", type=int, default=16)
    parser.add_argument("--z", type=float, default=2.0)
    parser.add_argument("--eval-games", type=int, default=8192)
    parser.add_argument("--eval-replicates", type=int, default=1)
    parser.add_argument("--attacker-from", type=Path,
                        help="Score a frozen attacker without collecting or valuing rows")
    parser.add_argument("--seed", type=int, default=20261021)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    ctx = Context(args.target, args.device)
    source_hash = hashlib.sha256(runner.P22_PATH.read_bytes() if ctx.opening is not None
                                 else b"pure_b").hexdigest()
    save_json(args.out / "manifest.json", {"target": args.target, "rollin": args.rollin,
              "rollin_games_per_mode": args.rollin_games, "infosets": args.infosets,
              "draws": args.draws, "z": args.z, "seed": args.seed,
              "opening_sha256": source_hash, "response_roots": len(ctx.rows),
              "continuation": "P1 target, P2 B after forced action"})
    if args.attacker_from is not None:
        source = args.attacker_from
        source_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
        if source_manifest["target"] != args.target:
            raise ValueError("Frozen attacker target does not match --target")
        saved = json.loads((source / "attacker.json").read_text(encoding="utf-8"))
        attacker = {(int(hid), int(hand)): int(action)
                    for hid, hand, action in saved["rows"]}
        infosets = [None] * int(source_manifest["infosets"])
        event(args.out, "loaded_attacker", source=str(source), changed_rows=len(attacker))
    else:
        visits: Counter = Counter()
        for i, mode in enumerate(args.rollin):
            seen, _, _ = collect_games(ctx, args.rollin_games, args.seed + 100 + i, mode)
            visits.update(seen)
            event(args.out, "rollin", mode=mode, games=args.rollin_games,
                  unique_infosets=len(visits), p2_decisions=sum(seen.values()))
        infosets = choose_infosets(visits, args.infosets)
        event(args.out, "selected", count=len(infosets),
              first=sum(hid.bit_count() == 1 for hid, _ in infosets),
              rollin_decision_coverage=sum(visits[key] for key in infosets) /
              max(1, sum(visits.values())))
        attacker = value_panel(ctx, infosets, args.draws, args.seed + 200,
                               args.out, args.z)
        save_json(args.out / "attacker.json", {"fallback": "B", "rows": [
            [str(hid), hand, action] for (hid, hand), action in sorted(attacker.items())]})
    replicate_b = []
    replicate_a = []
    replicate_diff = []
    covered = total_decisions = changed = 0
    for rep in range(args.eval_replicates):
        _, baseline, _ = collect_games(ctx, args.eval_games,
                                       args.seed + 300 + rep, "B")
        _, candidate, stats = collect_games(ctx, args.eval_games,
                                            args.seed + 300 + rep, "B", attacker)
        replicate_b.append(float((1.0 - baseline.mean()) / 2))
        replicate_a.append(float((1.0 - candidate.mean()) / 2))
        replicate_diff.append(float((candidate - baseline).mean()))
        covered += stats["covered_decisions"]
        changed += stats["changed_decisions"]
        total_decisions += stats["total_p2_decisions"]
        if (rep + 1) % max(1, args.eval_replicates // 8) == 0 or rep + 1 == args.eval_replicates:
            event(args.out, "evaluation_progress", completed=rep + 1,
                  total=args.eval_replicates,
                  p1_win_vs_b=float(np.mean(replicate_b)),
                  p1_win_vs_attacker=float(np.mean(replicate_a)),
                  p2_payoff_gain=float(np.mean(replicate_diff)))
    delta = np.asarray(replicate_diff)
    gain_se = (float(delta.std(ddof=1) / np.sqrt(len(delta)))
               if len(delta) > 1 else None)
    summary = {"target": args.target, "selected_infosets": len(infosets),
               "changed_rows": len(attacker), "p1_win_vs_b": float(np.mean(replicate_b)),
               "p1_win_vs_attacker": float(np.mean(replicate_a)),
               "p2_payoff_gain": float(delta.mean()),
               "p2_payoff_gain_se": gain_se,
               "attacker_decision_coverage": covered / max(1, total_decisions),
               "attacker_changed_decision_count": changed,
               "replicate_p1_win_vs_b": replicate_b,
               "replicate_p1_win_vs_attacker": replicate_a,
               "replicate_p2_payoff_gain": replicate_diff,
               "games_per_replicate": args.eval_games}
    save_json(args.out / "summary.json", summary)
    event(args.out, "complete", **summary)


if __name__ == "__main__":
    main()
