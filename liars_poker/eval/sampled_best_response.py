"""Sample whole games against a frozen, receding-horizon best responder.

Opponent hands are integrated out with exact blocker-aware posteriors. Search
uses CALL leaves, including in games that also allow Exact. Each returned row
contains independent seat trajectories, not an exact exploitability value.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import t

from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.infoset import is_terminal_action


def score_trajectory(solver, hand: int, seat: int, uniforms,
                     *, prefetch: bool = True) -> float:
    """Score one responder hand, sampling opponent actions on full support."""
    history = 0
    for decision in range(solver.k + 1):
        actor = history.bit_count() % 2
        reach = solver._reach(history, seat)
        belief = solver.blockers_by_player[seat][hand] * reach
        mass = float(belief.sum())
        if not np.isfinite(mass) or mass <= 0:
            raise FloatingPointError("Scoring reached an impossible posterior")
        if actor == seat:
            if prefetch and isinstance(solver, BatchedLimitedBestResponse):
                solver._prefetch(history, hand, seat)
            action = solver._choice(history, hand, seat)
            if is_terminal_action(action):
                return solver._win(history, hand, seat, seat, reach, action) / mass
        else:
            probabilities = solver._probs(history)
            actions = solver._actions(history)
            columns = [solver.rules.action_column(action) for action in actions]
            action_mass = belief @ probabilities[:, columns]
            cumulative = np.cumsum(action_mass)
            if not np.isfinite(cumulative[-1]) or cumulative[-1] <= 0:
                raise FloatingPointError("Opponent has no finite legal probability mass")
            pick = min(int(np.searchsorted(cumulative, uniforms[decision] * cumulative[-1],
                                           side="right")), len(actions) - 1)
            action = actions[pick]
            if is_terminal_action(action):
                return solver._win(history, hand, seat, actor,
                                   reach * probabilities[:, columns[pick]], action) / action_mass[pick]
        history |= 1 << action
    raise RuntimeError("Game exceeded its finite claim horizon")


def sample_scores(solver, *, games: int, seed: int = 17, start_game: int = 0,
                  trajectory_batch_size: int = 32) -> np.ndarray:
    """Return reproducible seat scores; splitting into shards changes no draws.

Depth-one responder choices at a common depth are batched across trajectories.
The two seats use independent RNG streams and their own marginal hand laws.
"""
    if games < 1 or start_game < 0 or seed < 0 or trajectory_batch_size < 1:
        raise ValueError("Invalid sampling counts or seed")
    scores = np.empty((games, 2), dtype=np.float64)
    for seat in (0, 1):
        weights = solver.hand_weights_by_player[seat]
        for offset in range(0, games, trajectory_batch_size):
            count = min(trajectory_batch_size, games - offset)
            hands = np.empty(count, dtype=np.int64)
            uniforms = np.empty((count, solver.k + 1))
            for index in range(count):
                random = np.random.default_rng(np.random.SeedSequence([seed, start_game + offset + index, seat]))
                hands[index] = random.choice(len(weights), p=weights / weights.sum())
                uniforms[index] = random.random(solver.k + 1)
            if solver.depth != 1 or not isinstance(solver, BatchedLimitedBestResponse):
                for index in range(count):
                    scores[offset + index, seat] = score_trajectory(
                        solver, int(hands[index]), seat, uniforms[index])
                continue
            histories = [0] * count
            active = list(range(count))
            for decision in range(solver.k + 1):
                if not active:
                    break
                actor = decision % 2
                if actor == seat:
                    choices = solver.depth_one_choices_many(
                        [histories[index] for index in active], hands[active], seat)
                else:
                    solver._fetch([histories[index] for index in active])
                continuing = []
                for position, index in enumerate(active):
                    history, hand = histories[index], int(hands[index])
                    reach = solver._reach(history, seat)
                    belief = solver.blockers_by_player[seat][hand] * reach
                    if actor == seat:
                        action = int(choices[position])
                        mass = float(belief.sum())
                    else:
                        probabilities = solver._probs(history)
                        actions = solver._actions(history)
                        columns = [solver.rules.action_column(action) for action in actions]
                        masses = belief @ probabilities[:, columns]
                        cumulative = np.cumsum(masses)
                        if not np.isfinite(cumulative[-1]) or cumulative[-1] <= 0:
                            raise FloatingPointError("Invalid opponent action distribution")
                        pick = min(int(np.searchsorted(cumulative, uniforms[index, decision] * cumulative[-1],
                                                       side="right")), len(actions) - 1)
                        action = actions[pick]
                        reach = reach * probabilities[:, columns[pick]]
                        mass = float(masses[pick])
                    if not np.isfinite(mass) or mass <= 0:
                        raise FloatingPointError("Invalid sampled posterior mass")
                    if is_terminal_action(action):
                        scores[offset + index, seat] = solver._win(history, hand, seat, actor, reach, action) / mass
                    else:
                        histories[index] |= 1 << action
                        continuing.append(index)
                active = continuing
            if active:
                raise RuntimeError("Game exceeded its finite claim horizon")
    if not np.isfinite(scores).all() or np.any(scores < -1e-7) or np.any(scores > 1 + 1e-7):
        raise FloatingPointError("Invalid sampled seat score")
    return scores


def summarize_scores(scores) -> dict:
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or len(values) < 1 or not np.isfinite(values).all():
        raise ValueError("Expected finite pairs of seat scores")
    count = len(values)
    means = values.mean(axis=0)
    error = (float(t.ppf(0.975, count - 1)) * np.sqrt(values.var(axis=0, ddof=1) / count)
             if count > 1 else None)
    half = float(np.linalg.norm(error)) if error is not None else None
    discovered = float(means.sum() - 1)
    return {"games_per_seat": count, "p_first": float(means[0]), "p_second": float(means[1]),
            "seat_ci95": [[float(mean - width), float(mean + width)] for mean, width in zip(means, error)]
            if error is not None else None,
            "exploitability_estimate": discovered,
            "low": discovered - half if half is not None else None,
            "high": discovered + half if half is not None else None,
            "uncertainty": "Monte Carlo only; does not bound best-response approximation error"}
