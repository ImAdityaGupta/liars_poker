from __future__ import annotations

import random
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

from .core import GameSpec, generate_deck, card_rank
from .infoset import CALL, EXACT, NO_CLAIM, InfoSet, is_terminal_action


class Rules:
    """Immutable action ordering and legality."""

    __slots__ = (
        "spec",
        "_claims",
        "_next_higher_indices",
        "_two_pair_ranks",
        "_two_pair_index",
        "_full_house_ranks",
        "_full_house_index",
    )

    def __init__(self, spec: GameSpec):
        self.spec = spec
        self._claims: Tuple[Tuple[str, int], ...] = self._build_claims()
        self._next_higher_indices: Tuple[Tuple[int, ...], ...] = tuple(
            tuple(range(i + 1, len(self._claims))) for i in range(len(self._claims))
        )

    @property
    def claims(self) -> Tuple[Tuple[str, int], ...]:
        return self._claims

    @property
    def two_pair_ranks(self) -> Tuple[Tuple[int, int], ...]:
        return self._two_pair_ranks

    @property
    def full_house_ranks(self) -> Tuple[Tuple[int, int], ...]:
        return self._full_house_ranks

    @property
    def action_count(self) -> int:
        return len(self._claims) + 1 + int(self.spec.allow_exact)

    @property
    def terminal_actions(self) -> Tuple[int, ...]:
        return (CALL, EXACT) if self.spec.allow_exact else (CALL,)

    @property
    def claim_columns(self) -> slice:
        return slice(1, len(self._claims) + 1)

    def action_column(self, action: int) -> int:
        if action == CALL:
            return 0
        if action == EXACT and self.spec.allow_exact:
            return len(self._claims) + 1
        if 0 <= action < len(self._claims):
            return action + 1
        raise ValueError(f"Invalid action {action} for this game")

    def column_action(self, column: int) -> int:
        if column == 0:
            return CALL
        if 1 <= column <= len(self._claims):
            return column - 1
        if column == len(self._claims) + 1 and self.spec.allow_exact:
            return EXACT
        raise ValueError(f"Invalid action column {column} for this game")

    def claim_requirements(self, claim_idx: int) -> Tuple[Tuple[int, int], ...]:
        if not 0 <= claim_idx < len(self._claims):
            raise ValueError(f"Invalid claim id {claim_idx}")
        kind, value = self._claims[claim_idx]
        if kind == "TwoPair":
            low, high = self.two_pair_ranks[value]
            return ((low, 2), (high, 2))
        if kind == "FullHouse":
            trip, pair = self.full_house_ranks[value]
            return ((trip, 3), (pair, 2))
        return ((value, {"RankHigh": 1, "Pair": 2, "Trips": 3, "Quads": 4}[kind]),)

    def claim_holds(self, claim_idx: int, rank_counts: Sequence[int]) -> bool:
        """Test a claim using counts indexed by rank (index zero is unused)."""
        return all(rank_counts[rank] >= need for rank, need in self.claim_requirements(claim_idx))

    def highest_true_claim(self, rank_counts: Sequence[int]) -> int:
        for claim_idx in range(len(self._claims) - 1, -1, -1):
            if self._claim_possible(claim_idx) and self.claim_holds(claim_idx, rank_counts):
                return claim_idx
        return NO_CLAIM

    def legal_actions_from_last(self, last_claim_idx: Optional[int]) -> Tuple[int, ...]:
        if last_claim_idx is None:
            candidates = range(len(self._claims))
        else:
            candidates = self._next_higher_indices[last_claim_idx]

        raises = tuple(idx for idx in candidates if self._claim_possible(idx))
        if last_claim_idx is None:
            return raises
        return self.terminal_actions + raises

    def legal_actions_for(self, infoset: InfoSet) -> Tuple[int, ...]:
        if infoset.history and is_terminal_action(infoset.history[-1]):
            return ()
        last_idx = InfoSet.last_claim_idx(infoset.history)
        if last_idx == NO_CLAIM:
            ref = None
        else:
            ref = last_idx
        return self.legal_actions_from_last(ref)

    def parse_action(self, text: str, legal: Sequence[int] | None = None) -> int:
        text = text.strip()
        if text.upper() == "CALL":
            action = CALL
        elif text.upper() == "EXACT" and self.spec.allow_exact:
            action = EXACT
        elif ":" in text:
            kind_str, value_str = text.split(":", 1)
            kind_norm = kind_str.strip().lower()
            if kind_norm == "twopair":
                parts = [p.strip() for p in value_str.split(",")]
                if len(parts) != 2:
                    raise ValueError(f"Invalid TwoPair action '{text}' (expected TwoPair:a,b).")
                try:
                    r1 = int(parts[0])
                    r2 = int(parts[1])
                except ValueError as exc:
                    raise ValueError(f"Invalid TwoPair ranks in action '{text}'") from exc
                low, high = sorted((r1, r2))
                rank_value = self._two_pair_index.get((low, high))
                if rank_value is None:
                    raise ValueError(f"Unknown TwoPair ranks in action '{text}'")
            elif kind_norm == "fullhouse":
                parts = [p.strip() for p in value_str.split(",")]
                if len(parts) != 2:
                    raise ValueError(f"Invalid FullHouse action '{text}' (expected FullHouse:a,b).")
                try:
                    trip = int(parts[0])
                    pair = int(parts[1])
                except ValueError as exc:
                    raise ValueError(f"Invalid FullHouse ranks in action '{text}'") from exc
                if trip == pair:
                    raise ValueError(f"FullHouse ranks must be distinct in action '{text}'")
                rank_value = self._full_house_index.get((trip, pair))
                if rank_value is None:
                    raise ValueError(f"Unknown FullHouse ranks in action '{text}'")
            else:
                try:
                    rank_value = int(value_str.strip())
                except ValueError as exc:
                    raise ValueError(f"Invalid rank value in action '{text}'") from exc
            action = None
            for idx, (kind, rank) in enumerate(self._claims):
                if kind.lower() == kind_norm and rank == rank_value:
                    action = idx
                    break
            if action is None:
                raise ValueError(f"Unknown claim: {text}")
        else:
            raise ValueError(f"Unrecognized action string: {text}")

        if legal is not None and action not in legal:
            raise ValueError(f"Action {text} not in legal set {legal}")
        return action

    def render_action(self, idx: int) -> str:
        if idx == CALL:
            return "CALL"
        if idx == EXACT and self.spec.allow_exact:
            return "EXACT"
        if not 0 <= idx < len(self._claims):
            raise ValueError(f"Invalid claim id {idx}")
        kind, rank = self._claims[idx]
        if kind == "TwoPair":
            low, high = self._two_pair_ranks[rank]
            return f"{kind}:{high},{low}"
        if kind == "FullHouse":
            trip, pair = self._full_house_ranks[rank]
            return f"{kind}:{trip},{pair}"
        return f"{kind}:{rank}"

    def _build_claims(self) -> Tuple[Tuple[str, int], ...]:
        claims: List[Tuple[str, int]] = []
        self._two_pair_ranks = tuple()
        self._two_pair_index = {}
        self._full_house_ranks = tuple()
        self._full_house_index = {}
        R = self.spec.ranks
        for kind in self.spec.claim_kinds:
            if kind == "RankHigh":
                for r in range(1, R + 1):
                    claims.append(("RankHigh", r))
            elif kind == "Pair":
                for r in range(1, R + 1):
                    claims.append(("Pair", r))
            elif kind == "TwoPair":
                pairs: List[Tuple[int, int]] = []
                for high in range(2, R + 1):
                    for low in range(1, high):
                        pairs.append((low, high))
                self._two_pair_ranks = tuple(pairs)
                self._two_pair_index = {pair: idx for idx, pair in enumerate(self._two_pair_ranks)}
                for idx in range(len(self._two_pair_ranks)):
                    claims.append(("TwoPair", idx))
            elif kind == "Trips":
                for r in range(1, R + 1):
                    claims.append(("Trips", r))
            elif kind == "FullHouse":
                houses: List[Tuple[int, int]] = []
                for trip in range(1, R + 1):
                    for pair in range(1, R + 1):
                        if pair == trip:
                            continue
                        houses.append((trip, pair))
                self._full_house_ranks = tuple(houses)
                self._full_house_index = {house: idx for idx, house in enumerate(self._full_house_ranks)}
                for idx in range(len(self._full_house_ranks)):
                    claims.append(("FullHouse", idx))
            elif kind == "Quads":
                for r in range(1, R + 1):
                    claims.append(("Quads", r))
            else:
                raise ValueError(f"Unsupported claim kind: {kind}")
        return tuple(claims)

    def _claim_possible(self, idx: int) -> bool:
        kind, _ = self._claims[idx]
        S = self.spec.suits
        if kind == "RankHigh":
            return S >= 1
        if kind == "Pair":
            return S >= 2 and (self.spec.hand_size * 2) >= 2
        if kind == "TwoPair":
            return self.spec.ranks >= 2 and S >= 2 and (self.spec.hand_size * 2) >= 4
        if kind == "Trips":
            return S >= 3 and (self.spec.hand_size * 2) >= 3
        if kind == "FullHouse":
            return self.spec.ranks >= 2 and S >= 3 and (self.spec.hand_size * 2) >= 5
        if kind == "Quads":
            return S >= 4 and (self.spec.hand_size * 2) >= 4
        return False


@lru_cache(maxsize=128)
def rules_for_spec(spec: GameSpec) -> Rules:
    return Rules(spec)


class Env:
    """Minimal Liar's Poker environment with deterministic starting seat (P1)."""

    def __init__(self, spec: GameSpec, seed: Optional[int] = None):
        self.spec = spec
        self.rules = rules_for_spec(spec)
        self._rng = random.Random(seed)
        self._seed = seed

        self._p1_hand: Tuple[int, ...] = tuple()
        self._p2_hand: Tuple[int, ...] = tuple()
        self._to_play: int = 0
        self._last_claim_idx: Optional[int] = None
        self._history: List[int] = []
        self._history_tuple: Tuple[int, ...] = ()
        self._legal_cached: Tuple[int, ...] = ()
        self._done: bool = False
        self._winner: Optional[int] = None
        self._refresh_legal()

    def _refresh_legal(self) -> None:
        if self._done:
            self._legal_cached = ()
        else:
            self._legal_cached = self.rules.legal_actions_from_last(self._last_claim_idx)

    def reset(
        self,
        seed: Optional[int] = None,
        hands: Optional[Tuple[Tuple[int, ...], Tuple[int, ...]]] = None,
    ) -> Dict:
        if seed is not None:
            self._rng = random.Random(seed)
            self._seed = seed

        if hands is None:
            deck = list(generate_deck(self.spec))
            self._rng.shuffle(deck)
            k = self.spec.hand_size
            self._p1_hand = tuple(sorted(deck[:k]))
            self._p2_hand = tuple(sorted(deck[k : 2 * k]))
        else:
            if len(hands) != 2:
                raise ValueError("hands must be a tuple of (p1_hand, p2_hand)")
            self._p1_hand = tuple(sorted(hands[0]))
            self._p2_hand = tuple(sorted(hands[1]))

        self._to_play = 0  # P1 always starts
        self._last_claim_idx = None
        self._history = []
        self._history_tuple = ()
        self._done = False
        self._winner = None
        self._refresh_legal()

        return self.observation_for(self.current_player())

    def reset_fast(
        self,
        seed: Optional[int] = None,
        hands: Optional[Tuple[Tuple[int, ...], Tuple[int, ...]]] = None,
    ) -> None:
        if seed is not None:
            self._rng = random.Random(seed)
            self._seed = seed

        if hands is None:
            deck = list(generate_deck(self.spec))
            self._rng.shuffle(deck)
            k = self.spec.hand_size
            self._p1_hand = tuple(sorted(deck[:k]))
            self._p2_hand = tuple(sorted(deck[k : 2 * k]))
        else:
            if len(hands) != 2:
                raise ValueError("hands must be a tuple of (p1_hand, p2_hand)")
            self._p1_hand = tuple(sorted(hands[0]))
            self._p2_hand = tuple(sorted(hands[1]))

        self._to_play = 0
        self._last_claim_idx = None
        self._history = []
        self._history_tuple = ()
        self._done = False
        self._winner = None
        self._refresh_legal()

    def current_player(self) -> str:
        return "P1" if self._to_play == 0 else "P2"

    def legal_actions(self) -> List[int]:
        if self._done:
            return []
        return list(self._legal_cached)

    def step(self, action: int) -> Dict:
        if self._done:
            raise RuntimeError("Episode already done")
        if action not in self._legal_cached:
            raise ValueError(f"Illegal action {action}; legal={list(self._legal_cached)}")

        if is_terminal_action(action):
            self._resolve_terminal(action)
            self._history.append(action)
            self._history_tuple = self._history_tuple + (action,)
            self._done = True
            self._refresh_legal()
            return self.observation_for(self.current_player())

        self._last_claim_idx = action
        self._history.append(action)
        self._history_tuple = self._history_tuple + (action,)
        self._to_play = 1 - self._to_play
        self._refresh_legal()
        return self.observation_for(self.current_player())

    def step_fast(self, action: int) -> Tuple[bool, Optional[int]]:
        if self._done:
            raise RuntimeError("Episode already done")
        if action not in self._legal_cached:
            raise ValueError(f"Illegal action {action}; legal={list(self._legal_cached)}")

        if is_terminal_action(action):
            self._resolve_terminal(action)
            self._history.append(action)
            self._history_tuple = self._history_tuple + (action,)
            self._done = True
            self._refresh_legal()
            return True, self._winner

        self._last_claim_idx = action
        self._history.append(action)
        self._history_tuple = self._history_tuple + (action,)
        self._to_play = 1 - self._to_play
        self._refresh_legal()
        return False, None

    def infoset_key(self, for_player: str) -> InfoSet:
        pid = 0 if for_player == "P1" else 1
        hand = self._p1_hand if pid == 0 else self._p2_hand
        return InfoSet(pid=pid, hand=hand, history=self._history_tuple)

    def observation_for(self, player: str) -> Dict:
        pid = 0 if player == "P1" else 1
        hand = self._p1_hand if pid == 0 else self._p2_hand
        legal = self.legal_actions() if player == self.current_player() else []
        return {
            "to_play": self.current_player(),
            "hand": hand,
            "last_claim_idx": self._last_claim_idx,
            "legal_actions": legal,
            "history": self._history_tuple,
            "terminal": self._done,
            "winner": None if self._winner is None else ("P1" if self._winner == 0 else "P2"),
            "infoset_key": self.infoset_key(player),
        }

    def parse_action(self, text: str, legal: Sequence[int] | None = None) -> int:
        return self.rules.parse_action(text, legal)

    def render_action(self, idx: int) -> str:
        return self.rules.render_action(idx)

    def _resolve_call(self) -> None:
        self._resolve_terminal(CALL)

    def _resolve_terminal(self, action: int) -> None:
        winner_label = resolve_terminal_winner(
            self.spec,
            self._history_tuple + (action,),
            self._p1_hand,
            self._p2_hand,
        )
        self._winner = 0 if winner_label == "P1" else 1


def resolve_call_winner(
    spec: GameSpec,
    history: Tuple[int, ...],
    p1_hand: Tuple[int, ...],
    p2_hand: Tuple[int, ...],
) -> str:
    """Return the winner label ('P1' or 'P2') when a CALL terminates the history."""

    if not history or history[-1] != CALL:
        raise ValueError("History must end with CALL to resolve a winner.")
    return resolve_terminal_winner(spec, history, p1_hand, p2_hand)


def resolve_terminal_winner(
    spec: GameSpec,
    history: Tuple[int, ...],
    p1_hand: Tuple[int, ...],
    p2_hand: Tuple[int, ...],
) -> str:
    """Resolve CALL or EXACT, with the terminal actor winning or losing outright."""
    rules = rules_for_spec(spec)
    if not history or history[-1] not in rules.terminal_actions:
        raise ValueError("History must end with an enabled terminal action.")
    if any(is_terminal_action(action) for action in history[:-1]):
        raise ValueError("History contains an earlier terminal action.")

    last_claim_idx = InfoSet.last_claim_idx(history[:-1])
    if last_claim_idx == NO_CLAIM:
        raise ValueError("A terminal action requires a preceding claim.")

    ranks = spec.ranks
    counts = [0] * (ranks + 1)

    for card in p1_hand:
        counts[card_rank(card, spec)] += 1
    for card in p2_hand:
        counts[card_rank(card, spec)] += 1

    if history[-1] == CALL:
        actor_wins = not rules.claim_holds(last_claim_idx, counts)
    else:
        actor_wins = rules.highest_true_claim(counts) == last_claim_idx
    actor_idx = (len(history) - 1) % 2
    winner_idx = actor_idx if actor_wins else 1 - actor_idx
    return "P1" if winner_idx == 0 else "P2"
