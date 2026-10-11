#!/usr/bin/env python3
"""Screen candidate Liar's Poker specs for how 'interesting' their claims are, from card combinatorics alone.

For each spec, enumerate both players' hand types with exact deal weights (card removal included) and report:
- claims: number of distinct claims (actions besides call);
- hand_types: distinct rank multisets per player;
- live: claims whose prior probability of being true is between 0.2 and 0.8;
- dead_true / dead_false: claims almost always true (> 0.95) or false (< 0.05);
- info: how much your own hand moves a claim's odds, the mean over claims of E_h |P(true | h) - P(true)|;
- info_live: the same, over live claims only;
- exact: whether a dense exact solve and evaluation is plausible (claims <= 22).
No equilibrium is computed; this is a cheap first filter.
"""
from __future__ import annotations

import sys
import types
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.modules.setdefault("fcntl", types.ModuleType("fcntl"))

import numpy as np

from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor
from liars_poker.core import GameSpec, card_rank, possible_starting_hands
from liars_poker.env import rules_for_spec

KINDS = {"h": "RankHigh", "p": "Pair", "2p": "TwoPair", "t": "Trips", "fh": "FullHouse", "q": "Quads"}


def parse(tag: str) -> GameSpec:
    r, s, h, kinds = tag.split("_")[:4]
    out, i = [], 0
    while i < len(kinds):
        for k in ("2p", "fh", "h", "p", "t", "q"):
            if kinds.startswith(k, i):
                out.append(KINDS[k])
                i += len(k)
                break
        else:
            raise ValueError(tag)
    return GameSpec(ranks=int(r[1:]), suits=int(s[1:]), hand_size=int(h[1:]), claim_kinds=tuple(out), suit_symmetry=True)


def screen(spec: GameSpec) -> dict:
    rules = rules_for_spec(spec)
    hands = possible_starting_hands(spec)
    counts = np.array([[sum(card_rank(c, spec) == rank for c in hand) for rank in range(1, spec.ranks + 1)] for hand in hands])
    prior = np.array([adjustment_factor(spec, (), h) for h in hands], dtype=float)
    joint = prior[:, None] * np.array([[adjustment_factor(spec, h, o) for o in hands] for h in hands], dtype=float)
    joint /= joint.sum()
    total = counts[:, None, :] + counts[None, :, :]
    probs, infos = [], []
    p_h = joint.sum(axis=1)
    for kind, value in rules.claims:
        if kind == "TwoPair":
            a, b = rules.two_pair_ranks[value]
            true = (total[:, :, a - 1] >= 2) & (total[:, :, b - 1] >= 2)
        elif kind == "FullHouse":
            a, b = rules.full_house_ranks[value]
            true = (total[:, :, a - 1] >= 3) & (total[:, :, b - 1] >= 2)
        else:
            need = {"RankHigh": 1, "Pair": 2, "Trips": 3, "Quads": 4}[kind]
            true = total[:, :, value - 1] >= need
        p = float((joint * true).sum())
        cond = (joint * true).sum(axis=1) / p_h
        probs.append(p)
        infos.append(float((p_h * np.abs(cond - p)).sum()))
    probs, infos = np.array(probs), np.array(infos)
    live = (probs >= 0.2) & (probs <= 0.8)
    return {"claims": len(probs), "hand_types": len(hands), "live": int(live.sum()),
            "dead_true": int((probs > 0.95).sum()), "dead_false": int((probs < 0.05).sum()),
            "info": float(infos.mean()), "info_live": float(infos[live].mean()) if live.any() else 0.0,
            "deck": spec.ranks * spec.suits, "cards_dealt": 2 * spec.hand_size}


def main() -> None:
    tags = sys.argv[1:] or [
        "r4_s4_h2_hp2pt", "r4_s4_h3_hp2pt", "r4_s4_h4_hp2pt", "r6_s4_h3_hpt", "r3_s4_h4_hp2ptfhq",
        "r5_s4_h3_hptq", "r5_s4_h4_hptq", "r4_s4_h3_hp2ptq", "r4_s4_h4_hp2ptq", "r7_s4_h3_hpt",
        "r5_s4_h3_hp2pt", "r5_s4_h4_hp2pt", "r5_s4_h3_hp2ptq", "r5_s4_h4_hp2ptq",
        "r6_s4_h3_hp2pt", "r6_s4_h4_hp2pt", "r6_s4_h3_hp2ptq", "r6_s4_h4_hp2ptq",
        "r5_s4_h4_hp2ptfhq", "r6_s4_h4_hp2ptfhq",
    ]
    print(f"{'spec':22s} {'claims':>6} {'hands':>5} {'deck':>4} {'dealt':>5} {'live':>4} {'deadT':>5} {'deadF':>5} {'info':>6} {'info_live':>9}")
    for tag in tags:
        r = screen(parse(tag))
        print(f"{tag:22s} {r['claims']:6d} {r['hand_types']:5d} {r['deck']:4d} {r['cards_dealt']:5d} {r['live']:4d} "
              f"{r['dead_true']:5d} {r['dead_false']:5d} {r['info']:6.3f} {r['info_live']:9.3f}")


if __name__ == "__main__":
    main()
