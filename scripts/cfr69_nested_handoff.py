"""Counterfactual P1 reach for repeated nested resolves after a saved prefix.

The played policy never sees P2's hand. P2's past action probabilities are
deliberately excluded from the pair weights supplied to a root gadget.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from scripts.benchmark_cfr69_opening_rollouts import deal_distribution


def response_index(c: int, r: int, k: int) -> int:
    """Index (c,r) in combinations(range(k), 2) order."""
    if not 0 <= c < r < k:
        raise ValueError("Invalid two-claim response root")
    return c * (2 * k - c - 1) // 2 + r - c - 1


def expand_local_response(history: tuple[int, ...], actions: list[int],
                          rows: np.ndarray, k: int) -> np.ndarray:
    """Map local [-1, claim, ...] columns to the game's [call, claim+1] layout."""
    if (len(history) < 2 or len(history) % 2 or
            len(actions) != k - history[-1] or
            actions != [-1, *range(history[-1] + 1, k)] or
            rows.ndim != 2 or rows.shape[1] != len(actions)):
        raise ValueError("Local response actions or row shape differ from root")
    expanded = np.zeros((rows.shape[0], k + 1), dtype=np.float32)
    expanded[:, 0] = rows[:, 0]
    for column, claim in enumerate(actions[1:], 1):
        expanded[:, claim + 1] = rows[:, column]
    return expanded


@dataclass
class P1PrefixPolicy:
    """Saved opening, optional saved first response, then resolved response rows."""

    opening: np.ndarray
    first_response: np.ndarray | None = None
    resolved: dict[tuple[int, ...], np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.opening = np.asarray(self.opening, dtype=np.float64)
        if self.opening.ndim != 2:
            raise ValueError("Opening must be [P1 hand, claim]")
        n, k = self.opening.shape
        if (np.any(self.opening < -1e-7) or
                not np.allclose(self.opening.sum(axis=1), 1, atol=1e-5)):
            raise ValueError("Invalid opening probabilities")
        if self.first_response is not None:
            self.first_response = np.asarray(self.first_response, dtype=np.float64)
            if self.first_response.shape != (k * (k - 1) // 2, n, k + 1):
                raise ValueError("Saved response table has wrong shape")

    @property
    def k(self) -> int:
        return self.opening.shape[1]

    @property
    def n(self) -> int:
        return self.opening.shape[0]

    def install(self, history: tuple[int, ...], rows: np.ndarray) -> None:
        """Install a locally solved response at an even-length P1 decision root."""
        if (len(history) < 2 or len(history) % 2 or
                any(a >= b for a, b in zip(history, history[1:])) or
                history[-1] >= self.k):
            raise ValueError("Invalid P1 response history")
        rows = np.asarray(rows, dtype=np.float64)
        if rows.shape != (self.n, self.k + 1):
            raise ValueError("Resolved response rows have wrong shape")
        if (np.any(rows < -1e-7) or
                not np.allclose(rows.sum(axis=1), 1, atol=1e-5) or
                np.any(rows[:, 1:history[-1] + 2] > 1e-7)):
            raise ValueError("Resolved response assigns mass to illegal actions")
        self.resolved[history] = rows

    def rows(self, history: tuple[int, ...]) -> np.ndarray:
        if history in self.resolved:
            return self.resolved[history]
        if len(history) == 2 and self.first_response is not None:
            row = self.first_response[response_index(*history, self.k)]
            if (np.any(row < -1e-7) or
                    not np.allclose(row.sum(axis=1), 1, atol=1e-5) or
                    np.any(row[:, 1:history[-1] + 2] > 1e-7)):
                raise ValueError(f"Invalid saved response at root {history}")
            return row
        raise KeyError(f"No saved P1 response for prior root {history}")

    @classmethod
    def from_files(cls, opening: Path, first_response: Path | None = None):
        path = (first_response / "response.npy" if first_response is not None
                and first_response.is_dir() else first_response)
        return cls(np.load(opening), np.load(path) if path is not None else None)


def counterfactual_pair_weights(spec, hands, prefix: P1PrefixPolicy,
                                history: tuple[int, ...]) -> tuple[np.ndarray, float]:
    """Exact deal chance times prior P1 action reach; exclude P2 action reach."""
    if (len(history) < 2 or len(history) % 2 or
            any(a >= b for a, b in zip(history, history[1:])) or
            history[-1] >= prefix.k):
        raise ValueError("Expected increasing even-length public history")
    pairs, deal = deal_distribution(spec, hands)
    if prefix.n != len(hands):
        raise ValueError("Prefix hand count differs from game")
    h0 = pairs[:, 0]
    weight = deal.astype(np.float64) * prefix.opening[h0, history[0]]
    for i in range(2, len(history), 2):
        weight *= prefix.rows(history[:i])[h0, history[i] + 1]
    total = float(weight.sum())
    if total <= 0:
        raise ValueError("P1 prefix cannot reach this public history")
    chance = np.zeros((prefix.n, prefix.n), dtype=np.float64)
    chance[pairs[:, 0], pairs[:, 1]] = weight / total
    return chance, total
