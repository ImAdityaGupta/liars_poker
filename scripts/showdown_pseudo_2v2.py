"""Hand-written pseudo-policy for 2v2 Showdown, and its comparison with the trained policy.

The rules (docs/policy_analysis/showdown_2v2_o4_4250.md):
  Opening: hold a 6 -> H6; hold a 5 -> H5; low pair -> own pair / own high card / H5;
           otherwise bluff H6 or H5.
  Later:   believe the opponent holds one card of each rank in their latest claim. If a legal
           claim is true from your cards plus that believed card, make it (in a first response,
           your top high card if one qualifies, otherwise the cheapest). If not, call when the
           claim is probably false (holdings without a named rank weighted by `lam`); otherwise
           semi-bluff the cheapest claim one card short.
Defaults are the pure rules; MIXED adds the policy's main mixes.

    python scripts/showdown_pseudo_2v2.py [--mixed] [--params JSON] [--skip-d1] [--out PATH]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from showdown_policy_tools import CALL, REPO, Game
from liars_poker.algo.br_limited_dense import LimitedBestResponse

POLICY = REPO / "artifacts/showdown_web_20261028/2v2/00004250i/average_policy"


class Pseudo2v2:
    def __init__(self, game: Game, *, lam_open=0.55, lam_later=0.1, call_below=0.66,
                 open_bluff_h6=0.6, pair_open=(0.4, 0.3, 0.3), open_5_h6=0.0, open_low_own=0.0,
                 resp_bluff=0.0, split_bluff=False, semibluff=1.0, refine=True):
        self.g, self.spec = game, game.spec
        self.lam_open, self.lam_later, self.call_below = lam_open, lam_later, call_below
        self.open_bluff_h6, self.pair_open = open_bluff_h6, pair_open
        self.open_5_h6, self.open_low_own = open_5_h6, open_low_own
        self.resp_bluff, self.split_bluff = resp_bluff, split_bluff
        self.semibluff, self.refine = semibluff, refine
        self._cache: dict[int, np.ndarray] = {}

    # --- the policy interface LimitedBestResponse expects ---
    def probabilities_for_hid(self, hid: int) -> np.ndarray:
        row = self._cache.get(hid)
        if row is None:
            actor = hid.bit_count() & 1
            row = np.array([self.row(actor, i, hid) for i in range(len(self.g.hands[actor]))])
            self._cache[hid] = row
        return row

    def onehot(self, mix: dict[int, float]) -> np.ndarray:
        row = np.zeros(self.g.A)
        for a, p in mix.items():
            if p > 0:
                row[self.g.rules.action_column(a)] += p
        return row / row.sum()

    # --- rules ---
    def claim(self, kind: str, r: int) -> int:
        return self.g.rules.claims.index((kind, r))

    def opening(self, hand) -> dict[int, float]:
        H = lambda r: self.claim("RankHigh", r)  # noqa: E731
        if 6 in hand:
            return {H(6): 1.0}
        if 5 in hand:
            return {H(5): 1 - self.open_5_h6, H(6): self.open_5_h6}
        if hand[0] == hand[1]:
            r = hand[0]
            p, h, b = self.pair_open
            return {self.claim("Pair", r): p, H(r): h, H(5): b}
        rest = 1 - self.open_low_own
        return {H(6): rest * self.open_bluff_h6, H(5): rest * (1 - self.open_bluff_h6), H(hand[1]): self.open_low_own}

    def row(self, actor: int, i: int, hid: int) -> np.ndarray:
        g = self.g
        hand = g.hands[actor][i]
        if hid == 0:
            return self.onehot(self.opening(hand))
        hist = g.history(hid, g.k)
        last = hist[-1]
        named = {r for r, _ in g.requirements(last)}
        own = g.counts[actor][i]
        # believed table: own cards plus one card of each named rank (at most the opponent's hand size)
        believed = own.copy()
        for r in sorted(named, reverse=True)[: self.spec.hand_size_for(1 - actor)]:
            believed[r] += 1
        legal = [a for a in g.legal(hid) if a != CALL]
        honest = [a for a in legal if g.rules.claim_holds(a, believed)]
        if honest:
            # a first response answers a high card with your own top card rather than a low one
            highs = [a for a in honest if g.family(a) == "H"]
            return self.onehot({highs[-1] if self.refine and len(hist) == 1 and highs else honest[0]: 1.0})
        short = [a for a in legal if sum(max(n - believed[r], 0) for r, n in g.requirements(a)) == 1]
        if not short:
            return self.onehot({CALL: 1.0})
        # call when the claim is probably false; holdings without a named rank count lam times
        lam = self.lam_open if len(hist) == 1 else self.lam_later
        deal_row = g.deal[i] if actor == 0 else g.deal[:, i]
        holds = np.array([any(c[r] > 0 for r in named) for c in g.counts[1 - actor]])
        w = deal_row * np.where(holds, 1.0, lam)
        truth = g.truth[last][i] if actor == 0 else g.truth[last][:, i]
        if float(w @ truth / w.sum()) < self.call_below:
            # a first-response bluff pairs the opponent's rank and/or takes the cheapest short claim
            bluff = self.resp_bluff if len(hist) == 1 else 0.0
            pair_up = [a for a in short if any(r in named and own[r] == 0 and n == 2 for r, n in g.requirements(a))]
            spots = {(pair_up or short)[0], short[0]} if self.split_bluff else {(pair_up or short)[0]}
            return self.onehot({CALL: 1 - bluff, **{a: bluff / len(spots) for a in spots}})
        return self.onehot({short[0]: self.semibluff, CALL: 1 - self.semibluff})


MIXED = {"open_5_h6": 0.15, "open_low_own": 0.1, "resp_bluff": 0.15, "split_bluff": True, "semibluff": 0.5}


# ---------- comparison ----------
def agreement(g: Game, pseudo: Pseudo2v2, nodes):
    """Reach-weighted total-variation distance from the policy, along the policy's own tree, by ply."""
    num, den = {}, {}
    for hid, r0, r1 in nodes:
        actor = hid.bit_count() & 1
        wm = (g.deal @ r1) * r0 if actor == 0 else (r0 @ g.deal) * r1
        tv = 0.5 * np.abs(g.probs(hid) - pseudo.probabilities_for_hid(hid)).sum(1)
        ply = min(hid.bit_count(), 3)
        num[ply] = num.get(ply, 0) + float(wm @ tv)
        den[ply] = den.get(ply, 0) + float(wm.sum())
    total = sum(num.values()) / sum(den.values())
    return total, {k: num[k] / den[k] for k in sorted(num)}


def head_to_head(g: Game, pseudo: Pseudo2v2, pseudo_seat: int, prune=1e-8) -> float:
    """Exact P1 win probability with the pseudo-policy in one seat and the trained policy in the other."""
    probs = lambda seat, hid: pseudo.probabilities_for_hid(hid) if seat == pseudo_seat else g.probs(hid)  # noqa: E731
    _, terms = g.tree(prune, probs)
    mass = sum(M.sum() for _, _, M in terms)
    return g.p1_wins(terms) / mass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-d1", action="store_true")
    ap.add_argument("--params", default="{}", help="JSON overrides for Pseudo2v2")
    ap.add_argument("--mixed", action="store_true", help="start from MIXED rather than the pure rules")
    ap.add_argument("--out")
    a = ap.parse_args()
    g = Game(POLICY)
    params = {**(MIXED if a.mixed else {}), **json.loads(a.params)}
    pseudo = Pseudo2v2(g, **params)
    nodes, terms = g.tree(1e-7)
    self_p1 = g.p1_wins(terms) / sum(M.sum() for _, _, M in terms)
    tv, tv_by_ply = agreement(g, pseudo, nodes)
    res = {"params": params, "policy_self_play_p1": self_p1, "tv": tv, "tv_by_ply": tv_by_ply,
           "pseudo_p1_vs_policy": head_to_head(g, pseudo, 0),
           "policy_p1_vs_pseudo_p2": head_to_head(g, pseudo, 1)}
    if not a.skip_d1:
        for seat in (0, 1):
            t = time.perf_counter()
            br = LimitedBestResponse(pseudo, depth=1)
            res[f"d1_attacker_seat{seat}"] = br.evaluate_seat(seat)["p"]
            res[f"d1_seconds_seat{seat}"] = time.perf_counter() - t
        res["pseudo_p1_vs_d1"] = 1 - res["d1_attacker_seat1"]
        res["pseudo_p2_vs_d1"] = 1 - res["d1_attacker_seat0"]
        res["d1_gap"] = 1 - res["pseudo_p1_vs_d1"] - res["pseudo_p2_vs_d1"]
    print(json.dumps(res, indent=1))
    if a.out:
        (REPO / a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
