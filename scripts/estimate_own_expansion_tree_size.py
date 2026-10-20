"""Expected own-claim expansion work per root against a uniformly random opponent.

At each traverser node with last claim ``c``, the legal claims are ``c+1..N`` (plus
CALL, scored exactly and not counted). A schedule gives the number of claims expanded
at the traverser's j-th own decision (``None`` means all legal claims); expanded claims
are drawn uniformly. The opponent then calls or raises uniformly over its legal
actions. Player 1 opens; when player 2 traverses, the opening claim is uniform.

Randomly initialised networks play uniformly, so this reproduces the 13 October
69-claim pilot. It ignores hands entirely and is not a trained-policy estimate.
"""

from __future__ import annotations

import argparse
import sys
from functools import lru_cache

SCHEDULES = {
    "full": [None],
    "cap16": [16],
    "30/12/6": [30, 12, 6],
    "full/4/2": [None, 4, 2],
    "full/4/1": [None, 4, 1],
    "full/2": [None, 2],
    "full/2/1": [None, 2, 1],
    "full/1": [None, 1],
}


def expected_work(claims: int, schedule: list[int | None], traverser: int) -> tuple[float, float]:
    """Return (own nodes, expanded own claim edges) per root."""

    @lru_cache(maxsize=None)
    def own(last: int, decision: int) -> tuple[float, float]:
        legal = claims - last
        if legal == 0:
            return 1.0, 0.0
        budget = schedule[min(decision, len(schedule) - 1)]
        expanded = legal if budget is None else min(budget, legal)
        nodes, edges = 1.0, float(expanded)
        for claim in range(last + 1, claims + 1):
            include = expanded / legal
            options = claims - claim + 1  # CALL plus every higher claim
            for reply in range(claim + 1, claims + 1):
                sub_nodes, sub_edges = own(reply, decision + 1)
                nodes += include * sub_nodes / options
                edges += include * sub_edges / options
        return nodes, edges

    if traverser == 0:
        return own(0, 0)
    nodes = edges = 0.0
    for opening in range(1, claims + 1):
        sub_nodes, sub_edges = own(opening, 0)
        nodes += sub_nodes / claims
        edges += sub_edges / claims
    return nodes, edges


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--claims", type=int, nargs="+", default=[30, 69])
    args = parser.parse_args()
    sys.setrecursionlimit(10_000)
    for claims in args.claims:
        for name, schedule in SCHEDULES.items():
            p1_nodes, p1_edges = expected_work(claims, schedule, 0)
            p2_nodes, p2_edges = expected_work(claims, schedule, 1)
            print(
                f"claims={claims:3d} {name:9s} "
                f"P1 nodes {p1_nodes:>10,.0f} edges {p1_edges:>10,.0f}   "
                f"P2 nodes {p2_nodes:>9,.0f} edges {p2_edges:>9,.0f}"
            )


if __name__ == "__main__":
    main()
