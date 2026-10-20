"""RM+ against predictive RM+ (PRM+) in self-play on small zero-sum matrix games.

Supports docs/explainers/predictive_regret_matching.md. Two experiments:

1. Alternation order: the order used by Farina et al. and OpenSpiel ("post": each new strategy
   has seen the opponent's latest one) against the order in liars_poker/algo/cfr_plus_dense.py
   ("pre": each player's new strategy is evaluated against the opponent's previous one).
2. Noise: Gaussian noise added to every observed instantaneous regret, post order only.

Usage: python scripts/predictive_regret_matching_toy.py
"""
from __future__ import annotations

import numpy as np


def regret_match(x: np.ndarray) -> np.ndarray:
    x = np.maximum(x, 0.0)
    s = x.sum()
    return x / s if s > 0 else np.full(len(x), 1.0 / len(x))


class PRMPlus:
    """RM+ when lam = 0; PRM+ with prediction m_t = lam * (last observed regret) otherwise."""

    def __init__(self, n: int, lam: float, rng: np.random.Generator, noise: float) -> None:
        self.R = np.zeros(n)
        self.m = np.zeros(n)
        self.z = np.full(n, 1.0 / n)
        self.lam, self.rng, self.noise = lam, rng, noise

    def next(self) -> np.ndarray:
        self.z = regret_match(self.R + self.lam * self.m)
        return self.z

    def observe(self, u: np.ndarray) -> None:
        r = u - self.z @ u + self.noise * self.rng.standard_normal(len(u))
        self.R = np.maximum(self.R + r, 0.0)
        self.m = r


def gap(A: np.ndarray, p: np.ndarray, q: np.ndarray) -> float:
    return float((A @ q).max() - (p @ A).min())


def self_play(A, T, *, lam, order, power, noise=0.0, seed=0) -> float:
    rng = np.random.default_rng(seed)
    n, k = A.shape
    P1, P2 = PRMPlus(n, lam, rng, noise), PRMPlus(k, lam, rng, noise)
    sx, sy = np.zeros(n), np.zeros(k)
    if order == "post":
        y = P2.next()
        for t in range(1, T + 1):
            x = P1.next()
            P2.observe(-(x @ A))  # the previous y observes its loss against the new x
            y = P2.next()         # the new y has seen x
            P1.observe(A @ y)     # x observes its loss against the new y
            sx += t ** power * x
            sy += t ** power * y
    else:
        y = np.full(k, 1.0 / k)
        for t in range(1, T + 1):
            x = P1.next()
            P1.observe(A @ y)     # x is evaluated against the previous y
            y = P2.next()         # y has not seen x
            P2.observe(-(x @ A))
            sx += t ** power * x
            sy += t ** power * y
    return gap(A, sx / sx.sum(), sy / sy.sum())


def games() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(3)
    out = {
        "biased RPS": np.array([[0, -1, 2], [1, 0, -1], [-1, 1, 0]], dtype=float),
        "2x2": np.array([[2, -1], [-1, 1]], dtype=float),
    }
    for g in range(4):
        out[f"random 5x5 #{g}"] = rng.uniform(-1, 1, (5, 5))
    return out


def main() -> None:
    print("Experiment 1: alternation order. Duality gap of the average at T = 100 / 1,000 / 10,000.")
    arms = [("post RM+ linear", 0.0, "post", 1), ("post PRM+ quadratic", 1.0, "post", 2),
            ("pre RM+ linear", 0.0, "pre", 1), ("pre PRM+ quadratic", 1.0, "pre", 2)]
    for name, A in games().items():
        cells = [f"{label}: " + " / ".join(f"{self_play(A, T, lam=lam, order=o, power=p):.1e}"
                                         for T in (100, 1000, 10000))
                 for label, lam, o, p in arms]
        print(f"  {name:14s} " + " | ".join(cells))

    print("\nExperiment 2: noise, post order, T = 3,000. Geometric mean over 4 games x 4 seeds.")
    noisy_games = [games()["biased RPS"]] + [g for k, g in games().items() if k.startswith("random")][:3]
    for noise in (0.0, 0.03, 0.1, 0.3, 1.0):
        for label, lam, power in (("RM+ linear", 0.0, 1), ("PRM+ quadratic", 1.0, 2),
                                  ("PRM+ lam 0.5 quadratic", 0.5, 2)):
            seeds = range(4) if noise > 0 else range(1)
            vals = [self_play(A, 3000, lam=lam, order="post", power=power, noise=noise, seed=s)
                    for A in noisy_games for s in seeds]
            geo = float(np.exp(np.mean(np.log(np.maximum(vals, 1e-14)))))
            print(f"  noise {noise:<4} {label:24s} {geo:.1e}")


if __name__ == "__main__":
    main()
