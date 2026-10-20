"""Exact CFR+ against predictive CFR+ (PRM+ at every information set) on small Liar's Poker specs.

Supports docs/explainers/predictive_regret_matching.md. Subclasses the exact dense solver without
changing it, and evaluates every checkpoint with the exact dense best response.

Two alternation orders:
- "pre" is CFRPlusDense.iterate(): recompute a player's strategy, then update its regrets. The
  second player is therefore evaluated against the first player's strategy from *before* this
  iteration's regret update.
- "post" (OpenSpiel, Farina et al.): update a player's regrets, then recompute its strategy at
  once, so the second player is evaluated against the first player's updated strategy.

Usage: python scripts/compare_predictive_cfr_plus_exact.py <6|12|18> <iterations> <out.jsonl>
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from liars_poker.algo.br_exact_dense_to_dense import best_response_dense  # noqa: E402
from liars_poker.algo.cfr_plus_dense import CFRPlusDense  # noqa: E402
from liars_poker.core import GameSpec  # noqa: E402

SPECS = {
    "6": GameSpec(ranks=3, suits=2, hand_size=2, claim_kinds=("RankHigh", "Pair"), suit_symmetry=True),
    "12": GameSpec(ranks=4, suits=3, hand_size=2, claim_kinds=("RankHigh", "Pair", "Trips"),
                   suit_symmetry=True),
    "18": GameSpec(ranks=4, suits=4, hand_size=2, claim_kinds=("RankHigh", "Pair", "TwoPair", "Trips"),
                   suit_symmetry=True),
}

ARMS = {
    "CFR+ pre, linear (repo order)": dict(predictive=False, avg_power=1, order="pre"),
    "CFR+ post, linear": dict(predictive=False, avg_power=1, order="post"),
    "PCFR+ pre, quadratic": dict(predictive=True, avg_power=2, order="pre"),
    "CFR+ post, quadratic": dict(predictive=False, avg_power=2, order="post"),
    "PCFR+ post, quadratic": dict(predictive=True, avg_power=2, order="post"),
    "PCFR+ post, linear": dict(predictive=True, avg_power=1, order="post"),
}


class PredictiveCFRPlus(CFRPlusDense):
    def __init__(self, spec: GameSpec, *, predictive: bool, avg_power: int, order: str) -> None:
        super().__init__(spec)
        self.predictive = predictive
        self.avg_power = avg_power
        self.order = order
        # Last counterfactual instantaneous regret at each of the player's own nodes.
        self.M = [np.zeros_like(self.R0), np.zeros_like(self.R1)]

    def _update_strategy_for_player(self, player: int) -> None:
        if not self.predictive:
            return super()._update_strategy_for_player(player)
        R = self.R0 if player == 0 else self.R1
        saved = R.copy()
        R += self.M[player]  # play regret matching on [R + m]^+; the stored state is unchanged
        try:
            super()._update_strategy_for_player(player)
        finally:
            R[...] = saved

    def _recorder(self, player: int):
        M = self.M[player]

        def record(hid: int, _opp_reach: np.ndarray, increment: np.ndarray) -> np.ndarray:
            M[hid, :, list(self.legal_cols[hid])] = increment
            return increment
        return record

    def iterate(self) -> None:
        self.iteration += 1
        weight = float(self.iteration) ** self.avg_power
        for player in (0, 1):
            if self.order == "pre":
                self._update_strategy_for_player(player)
            self._recompute_likelihoods()
            self._update_player(player, weight=weight, increment_transform=self._recorder(player))
            if self.order == "post":
                self._update_strategy_for_player(player)


def exploitability(spec: GameSpec, policy) -> float:
    _, meta = best_response_dense(spec, policy, store_state_values=False)
    first, second = meta["computer"].exploitability()
    return float(first + second - 1.0)


def main() -> None:
    spec_key, iterations, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    spec = SPECS[spec_key]
    checkpoints = {int(x) for x in np.geomspace(1, iterations, 25).round()}
    with out.open("w") as fh:
        for name, kwargs in ARMS.items():
            solver = PredictiveCFRPlus(spec, **kwargs)
            start = time.time()
            for t in range(1, iterations + 1):
                solver.iterate()
                if t in checkpoints:
                    row = {"spec": spec_key, "arm": name, "iteration": t,
                           "avg_expl": exploitability(spec, solver.average_policy()),
                           "seconds": round(time.time() - start, 2)}
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
            print(f"{name}: iteration {row['iteration']}, average exploitability {row['avg_expl']:.3g}",
                  flush=True)


if __name__ == "__main__":
    main()
