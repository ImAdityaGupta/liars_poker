"""Sampled tabular CFR+ pilot through P1's second claim in the 69-claim game.

P1 uses P22 as the opening fallback and B as its first-response fallback.
P2 has legal first replies and chooses B, J, or immediate call at a continuing
three-claim leaf. B/J leaf values come from batched suffix rollouts. This is a
cost and correctness pilot, not a solved whole-game policy.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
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
from liars_poker.infoset import CALL
from liars_poker.serialization import load_policy
from scripts.benchmark_cfr69_opening_rollouts import (
    BatchedOpeningRollout, deal_distribution,
)


@torch.inference_mode()
def rollout_three_claim_prefix(engine: BatchedOpeningRollout,
                               h0: np.ndarray, h1: np.ndarray,
                               claims: np.ndarray,
                               uniforms: np.ndarray) -> np.ndarray:
    """P1 payoff after public (c,r,a), averaging terminal calls analytically."""
    if claims.ndim != 2 or claims.shape[1] != 3:
        raise ValueError("claims must have shape (batch, 3)")
    device = engine.device
    h0_t = torch.as_tensor(h0.astype(np.int64), device=device)
    h1_t = torch.as_tensor(h1.astype(np.int64), device=device)
    prefix = torch.as_tensor(claims.astype(np.int64), device=device)
    last = prefix[:, 2]
    draw = torch.as_tensor(uniforms, dtype=torch.float32, device=device)
    active_ids = torch.arange(len(h0), device=device)
    history = torch.zeros((len(h0), engine.n_claims),
                          dtype=torch.float32, device=device)
    history.scatter_(1, prefix, 1.0)
    mass = torch.ones(len(h0), device=device)
    result = torch.zeros(len(h0), device=device)
    for depth in range(3, engine.n_claims):
        if active_ids.numel() == 0:
            break
        actor = depth & 1
        hand = h1_t if actor else h0_t
        features = torch.cat((engine.hand_features[hand], history), dim=1)
        logits = engine.model[actor](features)
        legal = engine.claim_indices[None, :] > last[:, None]
        logits[:, 1:].masked_fill_(~legal, -torch.inf)
        probs = torch.softmax(logits, dim=1)
        truth = engine.truth[last, h0_t, h1_t]
        sign = torch.where(truth, 1.0, -1.0)
        if actor == 0:
            sign = -sign
        result[active_ids] += mass * probs[:, 0] * sign
        mass *= 1.0 - probs[:, 0]
        keep = (mass >= 1e-12) & (last < engine.n_claims - 1)
        if not bool(keep.any()):
            break
        next_probs = probs[keep, 1:]
        thresholds = draw[active_ids[keep], depth] * next_probs.sum(dim=1)
        next_claim = (torch.cumsum(next_probs, dim=1)
                      <= thresholds[:, None]).sum(dim=1).clamp_max(engine.n_claims - 1)
        active_ids = active_ids[keep]
        h0_t = h0_t[keep]
        h1_t = h1_t[keep]
        history = history[keep]
        history.scatter_(1, next_claim[:, None], 1.0)
        last = next_claim
        mass = mass[keep]
    return result.cpu().numpy()


class LeafValues:
    MENU = ("B", "J", "Call")

    def __init__(self, b_path: Path, j_path: Path, *, device: str,
                 reps: int, batch_size: int, seed: int):
        self.engines = {
            "B": BatchedOpeningRollout(str(b_path), device),
            "J": BatchedOpeningRollout(str(b_path), device, opponent=str(j_path)),
        }
        self.rng = np.random.default_rng(seed)
        self.reps = reps
        self.batch_size = batch_size
        self.cache: dict[tuple[int, int, int, int, int, int], float] = {}
        self.requested = 0
        self.rollout_rows = 0
        self.rollout_seconds = 0.0

    def evaluate(self, requests: list[tuple[int, int, int, int, int, int]]) -> dict:
        self.requested += len(requests)
        missing = list(dict.fromkeys(key for key in requests if key not in self.cache))
        for key in missing:
            h0, h1, _, _, a, option = key
            if option == 2:
                true = bool(self.engines["B"].truth[a, h0, h1])
                self.cache[key] = 1.0 if true else -1.0
        for option, name in enumerate(self.MENU[:2]):
            group = [key for key in missing if key[-1] == option]
            engine = self.engines[name]
            for start in range(0, len(group), max(1, self.batch_size // self.reps)):
                chunk = group[start:start + max(1, self.batch_size // self.reps)]
                h0 = np.repeat([key[0] for key in chunk], self.reps).astype(np.uint8)
                h1 = np.repeat([key[1] for key in chunk], self.reps).astype(np.uint8)
                claims = np.repeat([key[2:5] for key in chunk], self.reps,
                                   axis=0).astype(np.uint8)
                uniforms = self.rng.random((len(h0), engine.n_claims),
                                           dtype=np.float32)
                started = time.perf_counter()
                values = rollout_three_claim_prefix(engine, h0, h1, claims,
                                                    uniforms)
                self.rollout_seconds += time.perf_counter() - started
                self.rollout_rows += len(h0)
                for key, value in zip(chunk, values.reshape(-1, self.reps).mean(1)):
                    self.cache[key] = float(value)
        return {key: self.cache[key] for key in requests}


class SampledStartCFRPlus:
    """Sparse external-sampling CFR+ with one batched leaf-evaluation call."""

    def __init__(self, b_path: Path, j_path: Path, opening_path: Path,
                 *, device: str, reps: int, batch_size: int, seed: int):
        policy, spec = load_policy(str(b_path))
        self.base = BatchedLimitedBestResponse(policy, depth=1)
        self.k = self.base.k
        self.opening = np.load(opening_path)
        if self.opening.shape != (len(self.base.hands), self.k):
            raise ValueError("P22 opening shape does not match B")
        self.leaves = LeafValues(b_path, j_path, device=device, reps=reps,
                                 batch_size=batch_size, seed=seed + 1)
        self.rng = np.random.default_rng(seed)
        self.pairs, self.pair_weights = deal_distribution(spec, self.base.hands)
        self.regrets: dict[tuple[int, int, int], np.ndarray] = {}
        self.averages: dict[tuple[int, int, int], np.ndarray] = {}
        self.average_visits: dict[tuple[int, int, int], int] = defaultdict(int)
        self.menu_regrets: dict[tuple[int, int], np.ndarray] = {}
        self.menu_averages: dict[tuple[int, int], np.ndarray] = {}
        self.iteration = 0
        self.node_visits = 0

    def _legal(self, history: tuple[int, ...]) -> list[int]:
        return list(range(self.k)) if not history else [CALL, *range(history[-1] + 1, self.k)]

    @staticmethod
    def _hid(history: tuple[int, ...]) -> int:
        return sum(1 << claim for claim in history)

    def _fallback(self, actor: int, history: tuple[int, ...], hand: int,
                  legal: list[int]) -> np.ndarray:
        if not history:
            return np.asarray(self.opening[hand], dtype=np.float64)
        row = np.asarray(self.base._probs(self._hid(history))[hand], dtype=np.float64)
        return row[[0 if action == CALL else action + 1 for action in legal]]

    def _strategy(self, actor: int, history: tuple[int, ...], hand: int,
                  legal: list[int]) -> np.ndarray:
        key = (actor, self._hid(history), hand)
        regrets = self.regrets.get(key)
        if regrets is not None and regrets.sum() > 0:
            return regrets / regrets.sum()
        fallback = self._fallback(actor, history, hand, legal)
        return fallback / fallback.sum()

    def _menu_strategy(self, history: tuple[int, ...], hand: int) -> np.ndarray:
        regrets = self.menu_regrets.get((self._hid(history), hand))
        if regrets is not None and regrets.sum() > 0:
            return regrets / regrets.sum()
        return np.full(len(self.leaves.MENU), 1.0 / len(self.leaves.MENU))

    def _sample(self, probs: np.ndarray) -> int:
        return int(self.rng.choice(len(probs), p=probs))

    def _build(self, history: tuple[int, ...], h0: int, h1: int,
               traverser: int, requests: list) -> dict:
        if len(history) == 3:
            probs = self._menu_strategy(history, h1)
            if traverser == 1:
                options = list(range(len(probs)))
            else:
                options = [self._sample(probs)]
            children = []
            for option in options:
                key = (h0, h1, *history, option)
                requests.append(key)
                children.append({"kind": "leaf", "key": key})
            return {"kind": "menu", "actor": 1, "history": history, "hand": h1,
                    "options": options, "probs": probs, "children": children}
        actor = len(history) & 1
        hand = h0 if actor == 0 else h1
        legal = self._legal(history)
        probs = self._strategy(actor, history, hand, legal)
        actions = legal if actor == traverser else [legal[self._sample(probs)]]
        children = []
        for action in actions:
            if action == CALL:
                last = history[-1]
                true = bool(self.base.truth[last][h0, h1])
                payoff = (1.0 if true else -1.0) if actor == 1 else (-1.0 if true else 1.0)
                children.append({"kind": "terminal", "p1_payoff": payoff})
            else:
                children.append(self._build((*history, action), h0, h1,
                                            traverser, requests))
        return {"kind": "decision", "actor": actor, "history": history,
                "hand": hand, "actions": actions, "legal": legal,
                "probs": probs, "children": children}

    def _backup(self, node: dict, traverser: int, values: dict) -> float:
        kind = node["kind"]
        sign = 1.0 if traverser == 0 else -1.0
        if kind == "terminal":
            return sign * node["p1_payoff"]
        if kind == "leaf":
            return sign * values[node["key"]]
        child_values = np.asarray([self._backup(child, traverser, values)
                                   for child in node["children"]], dtype=np.float64)
        if kind == "menu":
            actor = 1
            legal = list(range(len(node["probs"])))
            actions = node["options"]
            key = (self._hid(node["history"]), node["hand"])
            table = self.menu_regrets
            averages = self.menu_averages
        else:
            actor = node["actor"]
            legal = node["legal"]
            actions = node["actions"]
            key = (actor, self._hid(node["history"]), node["hand"])
            table = self.regrets
            averages = self.averages
        probs = node["probs"]
        if actor != traverser:
            if key not in averages:
                averages[key] = np.zeros(len(legal), dtype=np.float64)
            averages[key] += self.iteration * probs
            if kind == "decision":
                self.average_visits[key] += 1
            return float(child_values[0])
        node_value = float(np.dot(probs, child_values))
        increment = child_values - node_value
        if key not in table:
            table[key] = np.zeros(len(legal), dtype=np.float64)
        table[key] = np.maximum(table[key] + increment, 0.0)
        self.node_visits += 1
        return node_value

    def traverse(self, traverser: int) -> dict:
        pair = self.pairs[self.rng.choice(len(self.pairs), p=self.pair_weights)]
        h0, h1 = map(int, pair)
        requests = []
        started = time.perf_counter()
        tree = self._build((), h0, h1, traverser, requests)
        build_s = time.perf_counter() - started
        values = self.leaves.evaluate(requests)
        self._backup(tree, traverser, values)
        return {"traverser": traverser, "leaf_requests": len(requests),
                "build_seconds": build_s}

    def export_p1(self, min_visits: int = 1) -> tuple[np.ndarray, dict[int, np.ndarray]]:
        """Compile sparse sampled averages with P22/B at unvisited infosets."""
        opening = np.asarray(self.opening, dtype=np.float32).copy()
        rows: dict[int, np.ndarray] = {}
        for (actor, hid, hand), sums in self.averages.items():
            if (actor != 0 or sums.sum() <= 0
                    or self.average_visits[(actor, hid, hand)] < min_visits):
                continue
            probs = (sums / sums.sum()).astype(np.float32)
            if hid == 0:
                opening[hand] = probs
            elif hid.bit_count() == 2:
                row = rows.get(hid)
                if row is None:
                    row = np.asarray(self.base._probs(hid), dtype=np.float32).copy()
                    rows[hid] = row
                last = hid.bit_length() - 1
                legal = [CALL, *range(last + 1, self.k)]
                row[hand] = 0.0
                row[hand, [0 if action == CALL else action + 1
                           for action in legal]] = probs
        return opening, rows

    def save_p1(self, directory: Path, min_visits: int = 1) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        opening, rows = self.export_p1(min_visits)
        np.save(directory / "opening.npy", opening)
        hids = sorted(rows)
        (directory / "response_hids.json").write_text(
            json.dumps([str(hid) for hid in hids]), encoding="utf-8")
        if len(hids):
            np.save(directory / "response_rows.npy",
                    np.stack([rows[hid] for hid in hids]))
        else:
            np.save(directory / "response_rows.npy",
                    np.empty((0, len(self.base.hands), self.k + 1),
                             dtype=np.float32))
        (directory / "manifest.json").write_text(json.dumps({
            "iteration": self.iteration, "response_histories": len(hids),
            "opening_fallback": "P22", "response_fallback": "B",
            "after_cut": "B", "p2_leaf_menu": list(self.leaves.MENU),
            "distinct_rollout_leaves": len(self.leaves.cache),
            "min_average_visits": min_visits,
            "opening_hand_visits": [self.average_visits.get((0, 0, h), 0)
                                    for h in range(len(self.base.hands))],
        }, indent=2), encoding="utf-8")

    def evaluate_fixed(self, games: int, *, batch_size: int = 32768,
                       seed: int = 20261022, min_visits: int = 1) -> dict:
        """Paired whole games against fixed B and J (no fresh responder)."""
        opening, rows = self.export_p1(min_visits)
        rng = np.random.default_rng(seed)
        summary = {}
        for name in ("B", "J"):
            engine = self.leaves.engines[name]
            baseline_sum = candidate_sum = delta_sum = delta_sq = 0.0
            for at in range(0, games, batch_size):
                count = min(batch_size, games - at)
                pairs = self.pairs[rng.choice(len(self.pairs), size=count,
                                              p=self.pair_weights)]
                h0 = pairs[:, 0].astype(np.uint8)
                h1 = pairs[:, 1].astype(np.uint8)
                choice = rng.random(count)
                candidate_claim = (np.cumsum(opening[h0], axis=1)
                                   <= choice[:, None]).sum(axis=1).clip(0, self.k - 1)
                baseline_claim = (np.cumsum(self.opening[h0], axis=1)
                                  <= choice[:, None]).sum(axis=1).clip(0, self.k - 1)
                uniforms = rng.random((count, self.k), dtype=np.float32)
                base = engine.run(h0, h1, baseline_claim.astype(np.uint8), uniforms)
                candidate = engine.run(h0, h1, candidate_claim.astype(np.uint8),
                                       uniforms, p1_response_rows=rows)
                difference = (candidate - base) / 2.0
                baseline_sum += float(base.sum())
                candidate_sum += float(candidate.sum())
                delta_sum += float(difference.sum())
                delta_sq += float(np.square(difference).sum())
            gain = delta_sum / games
            se = max(delta_sq / games - gain * gain, 0.0) ** .5 / games ** .5
            summary[name] = {
                "baseline_p1_win": (baseline_sum / games + 1.0) / 2.0,
                "candidate_p1_win": (candidate_sum / games + 1.0) / 2.0,
                "paired_gain": gain, "paired_ci95": [gain - 1.96 * se,
                                                     gain + 1.96 * se],
                "games": games,
            }
        return summary

    def run(self, iterations: int, traversals_per_player: int, output: Path,
            *, snapshot_every: int = 10) -> None:
        output.parent.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        with output.open("a", encoding="utf-8") as stream:
            for iteration in range(1, iterations + 1):
                self.iteration = iteration
                record = defaultdict(float)
                for traverser in (0, 1):
                    for _ in range(traversals_per_player):
                        item = self.traverse(traverser)
                        record[f"leaf_requests_p{traverser+1}"] += item["leaf_requests"]
                        record["build_seconds"] += item["build_seconds"]
                row = {"iteration": iteration, "elapsed_seconds": time.perf_counter() - started,
                       "distinct_leaves": len(self.leaves.cache),
                       "rollout_rows": self.leaves.rollout_rows,
                       "rollout_seconds": self.leaves.rollout_seconds,
                       "regret_rows": len(self.regrets),
                       "menu_regret_rows": len(self.menu_regrets),
                       "node_visits": self.node_visits, **record}
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                print(json.dumps(row), flush=True)
                if iteration % snapshot_every == 0 or iteration == iterations:
                    self.save_p1(output.parent / f"policy_{iteration:04d}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blueprint", type=Path, required=True)
    parser.add_argument("--j-policy", type=Path, required=True)
    parser.add_argument("--opening", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--traversals-per-player", type=int, default=2)
    parser.add_argument("--rollout-reps", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=20261021)
    parser.add_argument("--snapshot-every", type=int, default=10)
    parser.add_argument("--evaluate-games", type=int, default=0)
    parser.add_argument("--min-average-visits", type=int, default=1)
    parser.add_argument("--evaluate-visit-thresholds", type=str, default="")
    args = parser.parse_args()
    if min(args.iterations, args.traversals_per_player,
           args.rollout_reps, args.batch_size) <= 0:
        parser.error("iteration, traversal, rollout and batch counts must be positive")
    solver = SampledStartCFRPlus(args.blueprint, args.j_policy, args.opening,
                                 device=args.device, reps=args.rollout_reps,
                                 batch_size=args.batch_size, seed=args.seed)
    solver.run(args.iterations, args.traversals_per_player, args.output,
               snapshot_every=args.snapshot_every)
    if args.evaluate_games:
        thresholds = ([int(value) for value in args.evaluate_visit_thresholds.split(",")]
                      if args.evaluate_visit_thresholds else [args.min_average_visits])
        if any(value < 1 for value in thresholds):
            parser.error("evaluation visit thresholds must be positive")
        summary = {str(value): solver.evaluate_fixed(args.evaluate_games,
                                                       min_visits=value)
                   for value in thresholds}
        (args.output.parent / "fixed_evaluation.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps({"event": "fixed_evaluation", "results": summary}),
              flush=True)


if __name__ == "__main__":
    main()
