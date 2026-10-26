"""Frozen, batched P1 third-decision rows with B fallback.

The lookup is indexed by the four *public* claims. The sampled P2 hand is never
an input to P1's policy. Local solves must supply a row for every P1 hand.
"""
from __future__ import annotations

from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np
import torch


def resolved_device(device: str | torch.device) -> torch.device:
    result = torch.device(device)
    if result.type == "cuda" and result.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return result


def public_rank(roots: np.ndarray, claim_count: int) -> np.ndarray:
    """Colexicographic rank of sorted four-claim histories."""
    roots = np.asarray(roots, dtype=np.int64)
    if roots.ndim != 2 or roots.shape[1] != 4:
        raise ValueError("Expected [root, four claims]")
    if len(roots) and (np.any(roots[:, 0] < 0) or
                       np.any(roots[:, -1] >= claim_count) or
                       np.any(np.diff(roots, axis=1) <= 0)):
        raise ValueError("Third-decision histories must contain increasing claims")
    return np.asarray([sum(comb(int(c), j + 1) for j, c in enumerate(root))
                       for root in roots], dtype=np.int64)


class SparseThirdDecisionOverlay:
    """Immutable sparse policy; dense public index and rows stay on one device."""

    def __init__(self, roots: np.ndarray, rows: np.ndarray, *, claim_count: int,
                 hand_count: int, device: str | torch.device = "cpu"):
        self.claim_count = int(claim_count)
        self.hand_count = int(hand_count)
        self.device = resolved_device(device)
        self.roots = np.asarray(roots, dtype=np.int16).reshape(-1, 4).copy()
        self.rows = np.asarray(rows, dtype=np.float32).copy()
        if self.rows.shape != (len(self.roots), hand_count, claim_count + 1):
            raise ValueError("Expected [root, P1 hand, call-or-claim] rows")
        ranks = public_rank(self.roots, claim_count)
        if len(set(ranks.tolist())) != len(ranks):
            raise ValueError("Duplicate third-decision public root")
        if (np.any(~np.isfinite(self.rows)) or np.any(self.rows < -1e-7) or
                not np.allclose(self.rows.sum(axis=2), 1, atol=1e-5)):
            raise ValueError("Third-decision rows must be probability distributions")
        for i, root in enumerate(self.roots):
            if np.any(self.rows[i, :, 1:int(root[-1]) + 2] > 1e-7):
                raise ValueError(f"Root {tuple(root)} assigns mass to an illegal claim")
        lookup = np.full(comb(claim_count, 4), -1, dtype=np.int32)
        lookup[ranks] = np.arange(len(ranks), dtype=np.int32)
        choose = np.zeros((claim_count, 5), dtype=np.int64)
        for c in range(claim_count):
            for j in range(1, 5):
                choose[c, j] = comb(c, j) if c >= j else 0
        self.lookup = torch.as_tensor(lookup, device=self.device)
        self.choose = torch.as_tensor(choose, device=self.device)
        self.tensor = torch.as_tensor(self.rows, device=self.device)

    @classmethod
    def load(cls, directory: Path, *, claim_count: int, hand_count: int,
             device: str | torch.device = "cpu") -> "SparseThirdDecisionOverlay":
        return cls(np.load(directory / "third_roots.npy"),
                   np.load(directory / "third_response.npy"),
                   claim_count=claim_count, hand_count=hand_count, device=device)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "third_roots.npy", self.roots)
        np.save(directory / "third_response.npy", self.rows)

    def rank_history(self, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return public ranks and sorted claims from one-hot four-claim rows."""
        if history.ndim != 2 or history.shape[1] != self.claim_count:
            raise ValueError("Wrong public-history shape")
        if history.device != self.device:
            raise ValueError("History and overlay must be on the same device")
        claims = torch.nonzero(history > 0, as_tuple=False)[:, 1].reshape(-1, 4)
        if claims.shape[0] != history.shape[0]:
            raise ValueError("Each third-decision history needs four claims")
        rank = sum(self.choose[claims[:, j], j + 1] for j in range(4))
        return rank, claims

    def apply(self, history: torch.Tensor, p1_hands: torch.Tensor,
              fallback: torch.Tensor) -> torch.Tensor:
        """Replace covered rows, leaving uncovered rows exactly as B supplied."""
        if fallback.shape != (history.shape[0], self.claim_count + 1):
            raise ValueError("Wrong fallback shape")
        if p1_hands.shape != (history.shape[0],):
            raise ValueError("Wrong P1 hand shape")
        if not len(self.roots):
            return fallback
        rank, _ = self.rank_history(history)
        index = self.lookup[rank].to(torch.long)
        covered = index >= 0
        if not bool(covered.any()):
            return fallback
        selected = self.tensor[index[covered], p1_hands[covered].long()]
        result = fallback.clone()
        result[covered] = selected
        return result

    def as_responder_rows(self) -> dict[int, np.ndarray]:
        """Rows keyed by the history bitset used by OverlayResponder."""
        return {sum(1 << int(c) for c in root): row
                for root, row in zip(self.roots, self.rows)}


class DenseFirstResponseOverlay:
    """Batched lookup for a saved complete first-response table."""

    def __init__(self, rows: np.ndarray, *, claim_count: int,
                 hand_count: int, device: str | torch.device = "cpu"):
        data = np.asarray(rows, dtype=np.float32)
        if data.shape != (comb(claim_count, 2), hand_count, claim_count + 1):
            raise ValueError("Expected complete first-response table")
        if (np.any(~np.isfinite(data)) or np.any(data < -1e-7) or
                not np.allclose(data.sum(axis=2), 1, atol=1e-5)):
            raise ValueError("First-response rows must be probability distributions")
        for i, (_, last) in enumerate(combinations(range(claim_count), 2)):
            if np.any(data[i, :, 1:last + 2] > 1e-7):
                raise ValueError(f"First-response root {i} assigns an illegal claim")
        self.claim_count = int(claim_count)
        self.device = resolved_device(device)
        self.rows = data
        self.tensor = torch.as_tensor(data, device=self.device)

    def apply(self, history: torch.Tensor, p1_hands: torch.Tensor) -> torch.Tensor:
        if (history.ndim != 2 or history.shape[1] != self.claim_count or
                history.device != self.device or
                p1_hands.shape != (history.shape[0],)):
            raise ValueError("Wrong first-response history, hand, or device")
        claims = torch.nonzero(history > 0, as_tuple=False)[:, 1].reshape(-1, 2)
        if claims.shape[0] != history.shape[0]:
            raise ValueError("Each first-response history needs two claims")
        c, r = claims[:, 0], claims[:, 1]
        index = c * (2 * self.claim_count - c - 1) // 2 + r - c - 1
        return self.tensor[index.long(), p1_hands.long()]

    def as_responder_rows(self) -> dict[int, np.ndarray]:
        return {sum(1 << c for c in root): self.rows[i]
                for i, root in enumerate(combinations(range(self.claim_count), 2))}


def empty_overlay(claim_count: int, hand_count: int,
                  device: str | torch.device = "cpu") -> SparseThirdDecisionOverlay:
    return SparseThirdDecisionOverlay(
        np.empty((0, 4), dtype=np.int16),
        np.empty((0, hand_count, claim_count + 1), dtype=np.float32),
        claim_count=claim_count, hand_count=hand_count, device=device)
