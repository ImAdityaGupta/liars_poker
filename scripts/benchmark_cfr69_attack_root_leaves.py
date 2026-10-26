"""Count depth-two attack leaves and time B/D1 continuations for a small sample.

This measures work from one P2 opening information set. It does not replace
the attacker's call leaves or assert that sampled continuation values improve
its achieved score.
"""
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

from liars_poker.serialization import load_policy
from liars_poker.algo.br_frozen_continuation import FrozenContinuationValue
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout
from scripts.cfr69_continuation_service import ContinuationValueService, ValueRequest
from scripts.evaluate_cfr69_nested_first import load_snapshot
from scripts.evaluate_cfr69_selective_two_step import TwoStepOverlay, prefetch_two_step
from scripts.run_cfr69_guarded_first_response import OverlayResponder


class CountingTwoStep(TwoStepOverlay):
    def __init__(self, policy, opening, rows, epsilon):
        super().__init__(policy, opening, rows, epsilon)
        self.leaf_keys: set[tuple[int, int]] = set()

    def _depth_one_action_values(self, hid, hand, seat):
        # This vectorized method is the depth-two search's second P2 turn.
        # Count leaves after P2 raises and P1 replies with another raise.
        bw = self.blockers[hand] * self._reach(hid, seat)
        baseline = float(bw.sum())
        for p2_action in self._actions(hid):
            if p2_action == -1:
                continue
            after_p2 = hid | (1 << p2_action)
            probs = self._probs(after_p2)
            for p1_action in self._actions(after_p2):
                if p1_action == -1:
                    continue
                mass = float(bw @ probs[:, p1_action + 1])
                if mass > 0 and (baseline <= 0 or mass >= self.epsilon * baseline):
                    self.leaf_keys.add((after_p2 | (1 << p1_action), hand))
        return super()._depth_one_action_values(hid, hand, seat)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blueprint", type=Path, required=True)
    ap.add_argument("--snapshot", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--opening", type=int, default=10)
    ap.add_argument("--p2-hand", type=int, default=0)
    ap.add_argument("--top-raises", type=int, default=2)
    ap.add_argument("--sample-leaves", type=int, default=16)
    ap.add_argument("--reps", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(1)
    base, spec = load_policy(str(args.blueprint))
    base.device = torch.device("cuda")
    base.model_p1.to(base.device)
    base.model_p2.to(base.device)
    base.eval()
    b_engine = BatchedOpeningRollout(str(args.blueprint), "cuda")
    d1_engine = BatchedOpeningRollout(str(args.blueprint), "cuda")
    n, k = len(b_engine.hands), b_engine.n_claims
    opening, rows = load_snapshot(args.snapshot, n, k)
    d1 = OverlayResponder(base, opening, rows, cache_size=80_000)
    d1_engine.responder = d1
    d1_engine.batch_responder = True
    d1_engine.responder_history_batch_size = 32
    d2 = CountingTwoStep(base, opening, rows, .005)
    hid = 1 << args.opening
    actions, values = d1._depth_one_action_values(hid, args.p2_hand, 1)
    positions = [i for i, action in enumerate(actions) if action != -1]
    positions.sort(key=lambda i: values[i], reverse=True)
    chosen = [int(actions[i]) for i in positions[:args.top_raises]]
    began = time.perf_counter()
    for action in chosen:
        if prefetch_two_step(d2, hid, args.p2_hand, action, 6000) < 0:
            raise RuntimeError("Candidate exceeded the prefetch cap")
        d2._next_opponent(hid | (1 << action), args.p2_hand, 1, 2,
                          planning=True)
    search_seconds = time.perf_counter() - began
    keys = sorted(d2.leaf_keys)
    # Measure the architecture used by the earlier learned-continuation pilot.
    # These fresh weights are untrained: this is inference cost, not accuracy.
    net = FrozenContinuationValue(spec, device="cuda")
    began = time.perf_counter()
    features = np.stack([
        net.encoder.encode(d2.hands[p2_hand],
                           tuple(i for i in range(k) if (leaf >> i) & 1))
        for leaf, p2_hand in keys
    ]) if keys else np.empty((0, net.encoder.input_dim), dtype=np.float32)
    encode_seconds = time.perf_counter() - began
    began = time.perf_counter()
    if len(features):
        net.predict_values(features, seat=1)
    network_seconds = time.perf_counter() - began
    rng = np.random.default_rng(20261023)
    chosen_keys = ([keys[i] for i in rng.choice(len(keys),
                    size=min(args.sample_leaves, len(keys)), replace=False)] if keys else [])
    measurements = []
    for option, engine in (("B", b_engine), ("D1", d1_engine)):
        service = ContinuationValueService({option: engine}, reps=args.reps,
                                           batch_size=131_072, seed=20261023)
        requests = []
        for leaf, p2_hand in chosen_keys:
            history = tuple(i for i in range(k) if (leaf >> i) & 1)
            for p1_hand in np.flatnonzero(d2.blockers[p2_hand] > 0):
                requests.append(ValueRequest(history, int(p1_hand), p2_hand, option))
        started = time.perf_counter()
        if requests:
            service.evaluate(requests)
        elapsed = time.perf_counter() - started
        measurements.append({"option": option, "sampled_leaves": len(chosen_keys),
                             "hand_pair_queries": len(requests),
                             "rollout_rows": service.rollout_rows,
                             "seconds": elapsed,
                             "seconds_per_sampled_leaf": elapsed / len(chosen_keys)
                             if chosen_keys else None})
    result = {"opening": args.opening, "p2_hand": args.p2_hand,
              "top_raises": args.top_raises, "candidate_claims": chosen,
              "call_leaf_search_seconds": search_seconds,
              "unique_continuation_leaves": len(keys),
              "untrained_network_feature_seconds": encode_seconds,
              "untrained_network_forward_seconds": network_seconds,
              "measurements": measurements}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
