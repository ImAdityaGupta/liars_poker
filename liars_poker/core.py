from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
from functools import lru_cache
import hashlib
import json
import os
from itertools import combinations
from numbers import Integral
from typing import List, Tuple


@dataclass(slots=True, frozen=True)
class GameSpec:
    """Immutable game specification (config).

    - ranks: number of ranks (1..r)
    - suits: number of suits per rank (1..4)
    - hand_size: P1 cards, and P2 cards unless overridden
    - claim_kinds: tuple of claim family names in priority order
    - suit_symmetry: if True, suits are interchangeable; hands are rank multisets
    - allow_exact: enable winning by identifying the highest true claim
    - hand_size_p2: optional P2 override; equal sizes canonicalize to no override
    """

    ranks: int
    suits: int
    hand_size: int
    claim_kinds: Tuple[str, ...] = ("RankHigh", "Pair")
    suit_symmetry: bool = False
    allow_exact: bool = False
    hand_size_p2: int | None = None

    def __post_init__(self) -> None:
        for size in self.hand_sizes:
            if isinstance(size, bool) or not isinstance(size, Integral) or size <= 0:
                raise ValueError("Hand sizes must be positive integers")
        if self.total_cards > self.ranks * self.suits:
            raise ValueError("The deck cannot supply both hands")
        if self.hand_size_p2 == self.hand_size:
            object.__setattr__(self, "hand_size_p2", None)

    @property
    def hand_sizes(self) -> tuple[int, int]:
        return self.hand_size, self.hand_size if self.hand_size_p2 is None else self.hand_size_p2

    @property
    def total_cards(self) -> int:
        return sum(self.hand_sizes)

    @property
    def asymmetric_hands(self) -> bool:
        return self.hand_size_p2 is not None

    def hand_size_for(self, pid: int) -> int:
        if pid not in (0, 1):
            raise ValueError("Player id must be 0 or 1")
        return self.hand_sizes[pid]

    def require_symmetric_hands(self, operation: str) -> None:
        if self.asymmetric_hands:
            raise ValueError(f"{operation} does not support asymmetric hand sizes")

    def to_dict(self) -> dict:
        data = {
            "ranks": self.ranks,
            "suits": self.suits,
            "hand_size": self.hand_size,
            "claim_kinds": list(self.claim_kinds),
            "suit_symmetry": self.suit_symmetry,
        }
        if self.allow_exact:
            data["allow_exact"] = True
        if self.asymmetric_hands:
            data["hand_size_p2"] = self.hand_size_p2
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "GameSpec":
        return cls(
            ranks=int(data["ranks"]),
            suits=int(data["suits"]),
            hand_size=int(data["hand_size"]),
            claim_kinds=tuple(data["claim_kinds"]),
            suit_symmetry=bool(data["suit_symmetry"]),
            allow_exact=bool(data.get("allow_exact", False)),
            hand_size_p2=data.get("hand_size_p2"),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    def __setstate__(self, state) -> None:
        names = ("ranks", "suits", "hand_size", "claim_kinds", "suit_symmetry", "allow_exact", "hand_size_p2")
        if len(state) not in (5, 6, 7):
            raise ValueError("Unsupported GameSpec pickle state")
        for name, value in zip(names, state):
            object.__setattr__(self, name, value)
        if len(state) == 5:
            object.__setattr__(self, "allow_exact", False)
        if len(state) < 7:
            object.__setattr__(self, "hand_size_p2", None)
        self.__post_init__()

    def to_short_str(self) -> str:
        kinds = ""
        kinds += "h" if "RankHigh" in self.claim_kinds else ""
        kinds += "p" if "Pair" in self.claim_kinds else ""
        kinds += "2p" if "TwoPair" in self.claim_kinds else ""
        kinds += "t" if "Trips" in self.claim_kinds else ""
        kinds += "fh" if "FullHouse" in self.claim_kinds else ""
        kinds += "q" if "Quads" in self.claim_kinds else ""
        sym = "ss" if self.suit_symmetry else "nss"
        suffix = "_exact" if self.allow_exact else ""
        sizes = f"{self.hand_size}-{self.hand_size_p2}" if self.asymmetric_hands else str(self.hand_size)
        return f"r{self.ranks}_s{self.suits}_h{sizes}_{kinds}_{sym}{suffix}"


def env_hash(spec: GameSpec) -> str:
    """Deterministic short fingerprint for the environment spec."""
    h = hashlib.sha1(spec.to_json().encode("utf-8")).hexdigest()
    return h[:12]


# --- Repo helpers ---

@lru_cache()
def repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


ARTIFACTS_ROOT = os.path.join(repo_root(), "artifacts")


# --- Card helpers ---

def generate_deck(spec: GameSpec) -> Tuple[int, ...]:
    """Return the canonical deck for the spec.

    - suit_symmetry False: cards are encoded rank/suit pairs as ints.
    - suit_symmetry True and suits > 1: deck is a multiset of ranks, one entry per suit copy.
    """

    if spec.suit_symmetry and spec.suits > 1:
        deck = []
        for rank in range(1, spec.ranks + 1):
            deck.extend([rank] * spec.suits)
        return tuple(deck)

    deck = []
    for rank in range(1, spec.ranks + 1):
        for suit in range(spec.suits):
            card_id = (rank - 1) * spec.suits + suit
            deck.append(card_id)
    return tuple(deck)


def card_rank(card: int, spec: GameSpec) -> int:
    if spec.suit_symmetry and spec.suits > 1:
        return card
    return card // spec.suits + 1


def card_display(card: int, spec: GameSpec) -> str:
    if spec.suit_symmetry and spec.suits > 1:
        return str(card)
    rank = card_rank(card, spec)
    suit = card % spec.suits
    if spec.suits <= 1:
        return str(rank)
    suffix = chr(ord("A") + suit)
    return f"{rank}{suffix}"

def hand_display(hand: list[int] | tuple[int, ...], spec: GameSpec) -> list[str]:
    return [card_display(c, spec) for c in hand]

def possible_starting_hands(spec: GameSpec, pid: int | None = None) -> List[Tuple[int, ...]]:
    """Enumerate a seat's hands; the seat is required for asymmetric games."""

    if pid is None:
        spec.require_symmetric_hands("Hand enumeration without a player id")
        pid = 0
    size = spec.hand_size_for(pid)
    deck = generate_deck(spec)
    hands = {
        tuple(sorted(hand))
        for hand in combinations(deck, size)
    }
    return sorted(hands)


def validate_deal(spec: GameSpec, hands: Tuple[Tuple[int, ...], Tuple[int, ...]]) -> None:
    """Validate explicit deals, including physical cards or rank multiplicities."""
    if len(hands) != 2:
        raise ValueError("hands must be a tuple of (p1_hand, p2_hand)")
    if tuple(map(len, hands)) != spec.hand_sizes:
        raise ValueError(f"Expected hand sizes {spec.hand_sizes}")
    if Counter((*hands[0], *hands[1])) - Counter(generate_deck(spec)):
        raise ValueError("The supplied hands exceed the deck's card availability")
