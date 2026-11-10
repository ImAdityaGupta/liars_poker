"""Heuristic reading of the 2v2 Showdown policy (docs/policy_analysis/showdown_2v2_o4_4250.md).

Sections (all exact over deals, on the self-play tree pruned at 1e-7 joint reach):
  hands     win probability of each hand in each seat
  classes   opening and early decisions by hand class
  nodes     per-hand strategy at the most-reached public histories
  stats     call rates, claim families, bluff rates, how rounds end
  trim      exact D1 against the policy with small probabilities removed
  ablate    exact D1 with the mixed pseudo-policy swapped in at one stage at a time

    python scripts/analyze_showdown_2v2_policy.py [section ...] [--out docs/data/...json]
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from showdown_policy_tools import CALL, FAMILY, REPO, Counter, Game, fmt_probs
from showdown_pseudo_2v2 import MIXED, POLICY, Pseudo2v2
from liars_poker.algo.br_limited_dense import LimitedBestResponse

CLASSES = ["66", "55", "low pair", "6 + other", "5 + low", "two low (1-4)"]


def hand_class(h) -> str:
    a, b = h
    if a == b:
        return {6: "66", 5: "55"}.get(a, "low pair")
    return "6 + other" if b == 6 else "5 + low" if b == 5 else "two low (1-4)"


def own_weights(g: Game, hid: int, r0, r1):
    actor = hid.bit_count() & 1
    return actor, ((g.deal @ r1) * r0 if actor == 0 else (r0 @ g.deal) * r1)


def hid_of(g: Game, *names) -> int:
    m = 0
    for nm in names:
        m |= 1 << next(a for a in range(g.k) if g.name(a) == nm)
    return m


def section_hands(g, nodes, terms, out):
    win = np.zeros_like(g.deal)
    mass = np.zeros_like(g.deal)
    for hid, _, M in terms:
        claim, claimant = hid.bit_length() - 1, (hid.bit_count() - 1) & 1
        win += M * (g.truth[claim] if claimant == 0 else ~g.truth[claim])
        mass += M
    p1 = win.sum(1) / mass.sum(1)
    p2 = 1 - win.sum(0) / mass.sum(0)
    out["hand_win"] = {g.hand_name(0, i): {"P1": p1[i], "P2": p2[i]} for i in range(len(p1))}
    print("hand: P1 win | P2 win")
    for i in range(len(p1)):
        print(f"  {g.hand_name(0, i)}: {p1[i]:.3f} | {p2[i]:.3f}")


def section_classes(g, nodes, terms, out):
    info = {hid: (r0, r1) for hid, r0, r1 in nodes}
    res = {}
    for hist in ([], ["H6"], ["H5"], ["H4"], ["H6", "P6"], ["H5", "H6"], ["H5", "P5"]):
        hid = hid_of(g, *hist)
        r0, r1 = info[hid]
        actor, wm = own_weights(g, hid, r0, r1)
        named = {r for a in g.history(hid, g.k)[-1:] for r, _ in g.requirements(a)}
        P = g.probs(hid)
        by = {}
        for i, hand in enumerate(g.hands[actor]):
            d = by.setdefault(hand_class(hand), Counter())
            for a in g.legal(hid):
                lab = g.name(a)
                kind, v = (g.rules.claims[a] if a != CALL else (None, None))
                if kind in ("Pair", "Trips", "Quads") and v in hand:
                    lab = f"{FAMILY[kind]}(own{'+named' if v in named else ''} rank)"
                elif kind == "RankHigh" and v == max(hand) and v < 5:
                    lab = "H(own top)"
                d[lab] += wm[i] * P[i, g.rules.action_column(a)]
        title = " ".join(hist) or "opening"
        print(f"\n{title} (reach {r0 @ g.deal @ r1:.3f})")
        res[title] = {}
        for c in CLASSES:
            if c in by and sum(by[c].values()) / wm.sum() >= 0.003:
                s = sum(by[c].values())
                res[title][c] = {"share": s / wm.sum(), **{k: v / s for k, v in by[c].most_common(6)}}
                print(f"  {c:14s} {s / wm.sum():5.1%}: " + ", ".join(f"{k} {v / s:.0%}" for k, v in by[c].most_common(4) if v / s >= 0.03))
    out["classes"] = res


def section_nodes(g, nodes, terms, out, top=12):
    info = {hid: (r0, r1) for hid, r0, r1 in nodes}
    mass = lambda h: info[h][0] @ g.deal @ info[h][1]  # noqa: E731
    for hid in sorted((h for h in info if h), key=mass, reverse=True)[:top]:
        r0, r1 = info[hid]
        actor, wm = own_weights(g, hid, r0, r1)
        pt = g.posterior_true(hid, actor, r1 if actor == 0 else r0)
        P = g.probs(hid)
        hist = " ".join(g.name(a) for a in g.history(hid, g.k))
        print(f"\n[{hist}] reach {mass(hid):.3f}, {'P1' if actor == 0 else 'P2'} acts; mix: {fmt_probs(g, (wm[:, None] * P).sum(0) / wm.sum(), 8, 0.01)}")
        for i in np.argsort(-wm):
            if wm[i] / wm.sum() >= 0.005:
                print(f"   {g.hand_name(actor, i)} w{wm[i] / wm.sum():5.1%} P(true) {pt[i]:.2f}: {fmt_probs(g, P[i], 5, 0.02)}")


def section_stats(g, nodes, terms, out):
    dec, calls, fam, false_, made = Counter(), Counter(), {}, Counter(), Counter()
    for hid, r0, r1 in nodes:
        actor, wm = own_weights(g, hid, r0, r1)
        ply = min(hid.bit_count(), 4)
        P = g.probs(hid)
        dec[ply] += wm.sum()
        J = g.deal * np.outer(r0, r1)
        for a in g.legal(hid):
            col = g.rules.action_column(a)
            if a == CALL:
                calls[ply] += wm @ P[:, col]
                continue
            fam.setdefault(ply, Counter())[g.family(a)] += wm @ P[:, col]
            Jm = J * (P[:, col][:, None] if actor == 0 else P[:, col][None, :])
            made[ply] += Jm.sum()
            false_[ply] += Jm[~g.truth[a]].sum()
    end, end_true, length = Counter(), Counter(), Counter()
    for hid, _, M in terms:
        claim = hid.bit_length() - 1
        end[g.family(claim)] += M.sum()
        end_true[g.family(claim)] += M[g.truth[claim]].sum()
        length[min(hid.bit_count(), 5)] += M.sum()
    tm = sum(end.values())
    out["stats"] = {
        "p1_self_play": g.p1_wins(terms) / tm,
        "terminal_mass": tm,
        "call_rate_by_ply": {k: calls[k] / dec[k] for k in sorted(dec) if k},
        "decision_reach_by_ply": dict(sorted(dec.items())),
        "claim_families_by_ply": {k: {f: v / sum(c.values()) for f, v in c.most_common()} for k, c in sorted(fam.items())},
        "false_when_made_by_ply": {k: false_[k] / made[k] for k in sorted(made)},
        "called_family": {k: {"share": v / tm, "true": end_true[k] / v} for k, v in end.most_common()},
        "claims_before_call": {k: v / tm for k, v in sorted(length.items())},
    }
    print(json.dumps(out["stats"], indent=1, default=float))


class Trimmed:
    """The policy with probabilities below `floor` removed and rows renormalized."""

    def __init__(self, g: Game, floor: float):
        self.g, self.spec, self.floor, self.c = g, g.spec, floor, {}

    def probabilities_for_hid(self, hid):
        if hid not in self.c:
            P = self.g.probs(hid).copy()
            P[P < self.floor] = 0
            self.c[hid] = P / P.sum(1, keepdims=True)
        return self.c[hid]


class Hybrid(Trimmed):
    """Trimmed policy, with the pseudo-policy at the chosen plies (3 = ply 3 and later)."""

    def __init__(self, g: Game, pseudo: Pseudo2v2, plies, floor=0.002):
        super().__init__(g, floor)
        self.pseudo, self.plies = pseudo, set(plies)

    def probabilities_for_hid(self, hid):
        if min(hid.bit_count(), 3) in self.plies:
            return self.pseudo.probabilities_for_hid(hid)
        return super().probabilities_for_hid(hid)


def d1(target) -> dict:
    v = [LimitedBestResponse(target, depth=1).evaluate_seat(s)["p"] for s in (0, 1)]
    return {"target_p1": 1 - v[1], "target_p2": 1 - v[0], "gap": v[0] + v[1] - 1}


def section_trim(g, nodes, terms, out):
    out["trim"] = {}
    for floor in (0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 1e-4, 1e-5):
        out["trim"][floor] = r = d1(Trimmed(g, floor))
        print(f"floor {floor:g}: target P1 {r['target_p1']:.4f}, P2 {r['target_p2']:.4f}, gap {r['gap']:.4f}", flush=True)


def section_ablate(g, nodes, terms, out):
    pseudo = Pseudo2v2(g, **MIXED)
    out["ablate"] = {}
    for plies in ([], [0], [1], [2], [3], [0, 1, 2, 3]):
        out["ablate"][str(plies)] = r = d1(Hybrid(g, pseudo, plies))
        print(f"pseudo at plies {plies}: target P1 {r['target_p1']:.4f}, P2 {r['target_p2']:.4f}, gap {r['gap']:.4f}", flush=True)


SECTIONS = {"hands": section_hands, "classes": section_classes, "nodes": section_nodes,
            "stats": section_stats, "trim": section_trim, "ablate": section_ablate}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sections", nargs="*", default=list(SECTIONS))
    ap.add_argument("--out")
    a = ap.parse_args()
    g = Game(POLICY)
    nodes, terms = g.tree(1e-7)
    out = {"policy": str(POLICY.relative_to(REPO)).replace("\\", "/"), "prune": 1e-7}
    for s in a.sections:
        SECTIONS[s](g, nodes, terms, out)
    if a.out:
        (REPO / a.out).write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
