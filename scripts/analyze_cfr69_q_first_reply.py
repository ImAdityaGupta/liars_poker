"""How P2 replies to P1's opening, and what it holds when it calls or raises: B, J, Q01, Q02, Q08 and R06.

Exact over the ordered deal distribution. P1's opening is B's unless stated; each Q's own optimized-early attacker
(the restricted-game best response against that Q, using its D1 continuation column) is also used as a P1 opening.
Q policies are saved P2 first-reply tables; their later play is B, so only the first reply is compared here. R06 also
saves P2's second decision; only its first reply is used, and its attacker is its own optimized-early policy.
For a single-rank claim "held" is the number of cards of that rank in P2's hand; for two pair and full house it is
the cards P2 holds toward the claim. Writes docs/figures/cfr69_q_first_reply.json and two figures. Nothing here trains
or plays games.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.core import possible_starting_hands
from liars_poker.serialization import load_policy
from scripts.analyze_cfr69_claim_support import HAND_CLASSES, HELD_COLORS, hand_class, requirements
from scripts.benchmark_cfr69_opening_rollouts import deal_distribution
from scripts.plot_cfr69_nested_m02_policy import FAMILY_COLORS, SHORT_NAMES, claim_short, family_blocks, policy_rows

A = ROOT / "artifacts"
Q = A / "cfr69_q_policy_compare_20261024"  # copied from the 5090's cfr69_p2_nested_meta_20261023
ROUNDS = ("Q01", "Q02", "Q08")
R06 = A / "cfr69_r_policy_compare_20261025"  # copied from the 5090's cfr69_r_meta_20261024
OUTPUT = ROOT / "docs/figures/cfr69_q_first_reply.json"
SHAPE_FIGURE = ROOT / "docs/experiments/69_claim/cfr69_q_first_reply_shape.png"
SUPPORT_FIGURE = ROOT / "docs/experiments/69_claim/cfr69_q_first_reply_support.png"
# B and J as in the M-series figures; the Q rounds use the Q dashboard's green, light to dark; R06 is violet.
COLOR = {"B": "#68788b", "J": "#b07a1a", "Q01": "#71c8aa", "Q02": "#3a9a7c", "Q08": "#1d5e4a", "R06": "#7a4fb3"}
CALL_COLOR = "#c9ced6"
TOP_OPENINGS = 10


def main() -> None:
    torch.set_num_threads(4)
    b, spec = load_policy(str(A / "cfr69_opening_rollout_bench_20261020/base_policy"))
    j, _ = load_policy(str(A / "cfr69_opening_rollout_bench_20261020/j_policy"))  # June production policy
    hands = possible_starting_hands(spec)
    n, k = len(hands), len(b.rules.claims)
    counts = b.encoder.encode_hands(hands, ())[:, :spec.ranks].astype(np.float32)
    held_counts = counts.astype(int)
    req = requirements(b.rules, spec.ranks)
    truth = ((held_counts[None, :, None, :] + held_counts[None, None, :, :]) >= req[:, None, None, :]).all(-1)
    base = BatchedLimitedBestResponse(b, depth=1)
    assert np.array_equal(truth, np.stack([np.asarray(t, dtype=bool) for t in base.truth]))
    single = (req > 0).sum(1) == 1
    held = np.where(single[None], (held_counts[:, None, :] * (req[None] > 0)).sum(2),
                    np.minimum(held_counts[:, None, :], req[None]).sum(2))  # [hand, claim], 0-4
    made = (held_counts[:, None, :] >= req[None]).all(2)
    implies = (req[:, None, :] >= req[None, :, :]).all(2)  # implies[r, c]: claim r being true makes c true
    classes = np.array([hand_class(row) for row in held_counts])
    pairs, prob = deal_distribution(spec, hands)
    deal = np.zeros((n, n))
    deal[pairs[:, 0], pairs[:, 1]] = prob
    blocks = family_blocks(b.rules.claims)
    kinds = [kind for kind, _, _ in blocks]
    family_of = np.zeros(k, dtype=int)
    for f, (_, lo, hi) in enumerate(blocks):
        family_of[lo:hi] = f

    first = np.arange(k, dtype=np.uint8)[:, None]
    reply = {"B": policy_rows(b, 1, counts, first), "J": policy_rows(j, 1, counts, first),
             **{name: np.load(Q / name.lower() / "p2_first.npy").astype(np.float64) for name in ROUNDS},
             "R06": np.load(R06 / "solve_r06/snapshot_02000/p2_first.npy").astype(np.float64)}
    assert np.abs(reply["B"] - np.load(Q / "pure_b_p2_first.npy")).max() < 1e-4  # the exported pure-B table
    no_history = np.empty((1, 0), dtype=np.uint8)
    b_opening = policy_rows(b, 0, counts, no_history)[0, :, 1:]  # [P1 hand, claim]
    attackers = {}
    for name in ROUNDS:
        chosen = np.load(Q / name.lower() / "attacker_policy.npz")["opening"].astype(int)
        assert chosen.min() >= 0 and chosen.max() < k
        attackers[f"D1({name})"] = np.eye(k)[chosen]
    chosen = np.load(R06 / "evaluation_r06/optimized_early_d1/early_policy.npz")["opening"].astype(int)
    assert chosen.min() >= 0 and chosen.max() < k
    attackers["D1(R06)"] = np.eye(k)[chosen]

    def per_opening(opening):
        """For each opening claim: P2's hand weight and posterior over P1's hand."""
        for c in range(k):
            w = deal * opening[:, c][:, None]
            w2 = w.sum(0)
            if w2.sum() < 1e-12:
                continue
            yield c, w2, w / np.clip(w2[None, :], 1e-300, None)

    def support(mass, true_mass):
        out = {}
        for kind, lo, hi in blocks:
            m, t, h = mass[:, lo:hi], true_mass[:, lo:hi], held[:, lo:hi]
            share = m.sum()
            if share <= 0:
                continue
            out[kind] = {"share": float(share / mass.sum()), "p_true": float(t.sum() / share),
                         "made_by_own_hand": float(m[made[:, lo:hi]].sum() / share),
                         "held": [float(m[h == c].sum() / share) for c in range(5)]}
        return out

    def ratio(a, b):
        return [float(x / y) if y > 1e-12 else None for x, y in zip(a, b)]

    out = {"p1_opening": "B", "by_opening_family": {}, "raise_support": {}, "by_hand_class": {}, "call_support": {},
           "top_openings": [], "distance_from_b": {}, "attackers": {}, "overall": {}}
    F = len(blocks)
    total = np.zeros(F)
    held_at = np.zeros((F, 5))
    claim_true_at = np.zeros((F, 5))
    acc = {name: {"call": np.zeros(F), "raises": np.zeros((F, F)), "jump": np.zeros(F), "implies": np.zeros(F),
                  "made": np.zeros(F), "true": np.zeros(F), "calls": np.zeros((F, 5)), "call_wins": np.zeros((F, 5)),
                  "raise_mass": np.zeros((n, k)), "raise_true": np.zeros((n, k)), "tv": np.zeros(F),
                  "class_call": np.zeros(5), "class_raises": np.zeros((5, F)), "class_made": np.zeros(5),
                  "class_true": np.zeros(5)} for name in reply}
    class_total = np.zeros(5)
    tops = []
    for c, w2, post in per_opening(b_opening):
        fo = family_of[c]
        legal = np.arange(c + 1, k)
        p_true = np.einsum("aij,ij->ja", truth[legal].astype(float), post)  # [P2 hand, raise]
        c_true = (truth[c] * post).sum(0)  # P(P1's opening is true | P2's hand)
        total[fo] += w2.sum()
        np.add.at(held_at[fo], held[:, c], w2)
        np.add.at(claim_true_at[fo], held[:, c], w2 * c_true)
        np.add.at(class_total, classes, w2)
        top = {"opening": claim_short(b.rules, c), "share_of_openings": float(w2.sum()),
               "p_opening_true": float(w2 @ c_true / w2.sum()), "policies": {}}
        for name, rows in reply.items():
            a = acc[name]
            row = rows[c]
            m = w2[:, None] * row[:, 1:][:, legal]  # [P2 hand, raise]
            a["call"][fo] += w2 @ row[:, 0]
            np.add.at(a["raises"][fo], family_of[legal], m.sum(0))
            a["jump"][fo] += m.sum(0) @ (legal - c)
            a["implies"][fo] += m[:, implies[legal, c]].sum()
            a["made"][fo] += m[made[:, legal]].sum()
            a["true"][fo] += (m * p_true).sum()
            np.add.at(a["calls"][fo], held[:, c], w2 * row[:, 0])
            np.add.at(a["call_wins"][fo], held[:, c], w2 * row[:, 0] * (1 - c_true))
            a["raise_mass"][:, legal] += m
            a["raise_true"][:, legal] += m * p_true
            a["tv"][fo] += .5 * w2 @ np.abs(row - reply["B"][c]).sum(1)
            np.add.at(a["class_call"], classes, w2 * row[:, 0])
            for f in range(F):
                np.add.at(a["class_raises"][:, f], classes, m[:, family_of[legal] == f].sum(1))
            np.add.at(a["class_made"], classes, (m * made[:, legal]).sum(1))
            np.add.at(a["class_true"], classes, (m * p_true).sum(1))
            raises = m.sum(0)
            best = int(np.argmax(raises)) if len(legal) else None
            top["policies"][name] = {"call_rate": float(w2 @ row[:, 0] / w2.sum()),
                                     "top_raise": None if best is None else
                                     [claim_short(b.rules, int(legal[best])), float(raises[best] / w2.sum())]}
        tops.append(top)
    out["top_openings"] = sorted(tops, key=lambda t: -t["share_of_openings"])[:TOP_OPENINGS]
    for name in reply:
        a = acc[name]
        out["overall"][name] = {"call_rate": float(a["call"].sum() / total.sum()),
                                "raise_p_true": float(a["true"].sum() / (total.sum() - a["call"].sum())),
                                "raise_made_by_own_hand": float(a["made"].sum() / (total.sum() - a["call"].sum())),
                                "raise_implies_opening": float(a["implies"].sum() / (total.sum() - a["call"].sum())),
                                "distance_from_b": float(a["tv"].sum() / total.sum())}
        out["by_opening_family"][name] = {}
        for f in range(F):
            if total[f] <= 0:
                continue
            raised = a["raises"][f].sum()
            out["by_opening_family"][name][kinds[f]] = {
                "share_of_openings": float(total[f] / total.sum()), "call_rate": float(a["call"][f] / total[f]),
                "raise_rate": float(raised / total[f]),
                "raise_family_of_raises": {kinds[g]: float(a["raises"][f, g] / raised) for g in range(F)
                                           if a["raises"][f, g] > 0},
                "mean_raise_jump_claims": float(a["jump"][f] / raised) if raised > 0 else None,
                "raise_implies_opening": float(a["implies"][f] / raised) if raised > 0 else None,
                "raise_made_by_own_hand": float(a["made"][f] / raised) if raised > 0 else None,
                "raise_p_true": float(a["true"][f] / raised) if raised > 0 else None,
                "distance_from_b": float(a["tv"][f] / total[f])}
        out["raise_support"][name] = support(a["raise_mass"], a["raise_true"])
        out["by_hand_class"][name] = {}
        for c, label in enumerate(HAND_CLASSES):
            raised = a["class_raises"][c].sum()
            out["by_hand_class"][name][label] = {
                "share_of_p2_hands": float(class_total[c] / class_total.sum()),
                "call_rate": float(a["class_call"][c] / class_total[c]),
                "raise_family_of_raises": {kinds[g]: float(a["class_raises"][c, g] / raised) for g in range(F)
                                           if a["class_raises"][c, g] > 0},
                "raise_made_by_own_hand": float(a["class_made"][c] / raised),
                "raise_p_true": float(a["class_true"][c] / raised)}
    for f in range(F):
        if total[f] <= 0:
            continue
        entry = {"share_of_openings": float(total[f] / total.sum()), "held_at_opening": (held_at[f] / total[f]).tolist(),
                 "opening_true_by_held": ratio(claim_true_at[f], held_at[f]), "policies": {}}
        for name in reply:
            called = acc[name]["calls"][f]
            entry["policies"][name] = {"call_rate": float(called.sum() / total[f]),
                                       "call_wins": float(acc[name]["call_wins"][f].sum() / called.sum()),
                                       "held_when_calling": (called / called.sum()).tolist(),
                                       "call_rate_by_held": ratio(called, held_at[f]),
                                       "call_wins_by_held": ratio(acc[name]["call_wins"][f], called)}
        out["call_support"][kinds[f]] = entry

    # Each Q's own optimized-early attacker as the P1 opening: what it opens, and how every P2 table meets it.
    for label, opening in attackers.items():
        mix = np.zeros(F)
        res = {name: np.zeros(4) for name in reply}  # reach, calls, call wins, raise true mass
        for c, w2, post in per_opening(opening):
            mix[family_of[c]] += w2.sum()
            legal = np.arange(c + 1, k)
            p_true = np.einsum("aij,ij->ja", truth[legal].astype(float), post)
            c_true = (truth[c] * post).sum(0)
            for name, rows in reply.items():
                row = rows[c]
                res[name] += [w2.sum(), w2 @ row[:, 0], w2 @ (row[:, 0] * (1 - c_true)),
                              (w2[:, None] * row[:, 1:][:, legal] * p_true).sum()]
        out["attackers"][label] = {
            "opening_families": {kinds[f]: float(mix[f] / mix.sum()) for f in range(F) if mix[f] > 0},
            "distinct_openings": int(len(np.unique(opening.argmax(1)))),
            "policies": {name: {"call_rate": float(r[1] / r[0]), "call_wins": float(r[2] / r[1]),
                                "raise_p_true": float(r[3] / (r[0] - r[1]))} for name, r in res.items()}}
    OUTPUT.write_text(json.dumps(out, indent=1), encoding="utf-8")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold", "figure.facecolor": "white",
                         "axes.facecolor": "white", "savefig.facecolor": "white"})
    names = list(reply)
    shown_open = [kind for kind in kinds if out["call_support"].get(kind, {}).get("share_of_openings", 0) >= .01]

    # Figure 1: P2's reply by opening family; below, its call rate after a pair by how much of the pair it holds, and
    # how often its raises are true or made by its own hand.
    fig, axes = plt.subplots(2, len(shown_open), figsize=(16, 8.6), gridspec_kw={"height_ratios": [.8, 1]})
    for col, kind in enumerate(shown_open):
        a = axes[0, col]
        y = np.arange(len(names))[::-1]
        for yi, name in zip(y, names):
            entry = out["by_opening_family"][name][kind]
            left = entry["call_rate"] * 100
            a.barh(yi, left, color=CALL_COLOR, height=.72, edgecolor="white", linewidth=1)
            for g in kinds:
                value = entry["raise_family_of_raises"].get(g, 0.) * entry["raise_rate"] * 100
                if value > 0:
                    a.barh(yi, value, left=left, color=FAMILY_COLORS[g], height=.72, edgecolor="white", linewidth=1)
                    left += value
            a.text(102, yi, f"{entry['mean_raise_jump_claims']:.0f}", va="center", fontsize=8.5, color="#4b5a6b")
        a.set_yticks(y, names)
        a.set_xlim(0, 100)
        a.spines["left"].set_visible(False)
        a.tick_params(axis="y", length=0)
        a.set_xlabel("Share of P2's replies (%)")
        a.set_title(f"After a {SHORT_NAMES[kind].lower()} opening\n"
                    f"({out['call_support'][kind]['share_of_openings'] * 100:.0f}% of B's openings)", fontsize=10)
    a = axes[1, 0]
    metrics = [(f"{SHORT_NAMES[kind]} opening:\n{label}", kind, key) for kind in shown_open
               for label, key in (("raise true", "raise_p_true"), ("raise made by own hand", "raise_made_by_own_hand"))]
    x = np.arange(len(metrics))
    width = .8 / len(names)
    for offset, name in enumerate(names):
        values = [out["by_opening_family"][name][kind][key] * 100 for _, kind, key in metrics]
        a.bar(x + (offset - (len(names) - 1) / 2) * width, values, width=width * .9, color=COLOR[name], label=name)
    a.set_xticks(x, [label for label, _, _ in metrics], fontsize=8.5)
    a.set_ylim(0, 80)
    a.set_ylabel("Share of P2's raises (%)")
    a.grid(axis="y", alpha=.15)
    a.set_axisbelow(True)
    a.set_title("How often P2's raise is true, and made by its own hand", fontsize=10)
    a = axes[1, 1]
    kind = "Pair"
    entry = out["call_support"][kind]
    held_shown = [h for h in range(5) if entry["held_at_opening"][h] >= .005]
    for name in names:
        a.plot(held_shown, [entry["policies"][name]["call_rate_by_held"][h] * 100 for h in held_shown],
               color=COLOR[name], linewidth=2, marker="o", markersize=5, label=name)
    a.plot(held_shown, [(1 - entry["opening_true_by_held"][h]) * 100 for h in held_shown], color="#1f2933",
           linewidth=1.2, linestyle="--", label="P1's pair false")
    a.set_xticks(held_shown)
    a.set_ylim(0, 60)
    a.set_xlabel("Cards of P1's pair rank P2 holds")
    a.set_ylabel("Probability (%)")
    a.grid(axis="y", alpha=.15)
    a.set_title("Calls after a pair opening, by cards of that rank P2 holds", fontsize=10)
    a.legend(frameon=False, fontsize=8.5, loc="upper right")
    handles = [plt.Rectangle((0, 0), 1, 1, color=CALL_COLOR)] + [
        plt.Rectangle((0, 0), 1, 1, color=FAMILY_COLORS[kind]) for kind in kinds]
    fig.legend(handles, ["Call"] + [f"Raise to {SHORT_NAMES[kind].lower()}" for kind in kinds],
               ncol=len(handles), frameon=False, loc="upper right", bbox_to_anchor=(.99, .955), fontsize=9)
    fig.subplots_adjust(left=.05, right=.95, top=.82, bottom=.1, wspace=.3, hspace=.62)
    fig.text(.02, axes[0, 0].get_position().y1 + .075, "P2's first reply to B's opening, by opening family  "
             "(right of each bar: mean raise jump, in claims)", fontsize=11.5, fontweight="bold", color="#1f2933")
    fig.text(.02, axes[1, 0].get_position().y1 + .05, "What P2's raises and calls rest on",
             fontsize=11.5, fontweight="bold", color="#1f2933")
    fig.suptitle("P2's first reply: B, J, the Q series and R06", x=.02, ha="left", fontsize=14, fontweight="bold")
    fig.savefig(SHAPE_FIGURE, dpi=170)
    plt.close(fig)

    # Figure 2: cards held toward P2's raise, by the raise's family.
    raise_kinds = [kind for kind in ("Pair", "TwoPair", "Trips", "FullHouse")
                   if all(kind in out["raise_support"][name] for name in names)]
    fig, axes = plt.subplots(1, len(raise_kinds), figsize=(16, 4.2), sharex=True)
    for col, kind in enumerate(raise_kinds):
        a = axes[col]
        y = np.arange(len(names))[::-1]
        for yi, name in zip(y, names):
            entry = out["raise_support"][name][kind]
            left = 0.
            for h, value in enumerate(entry["held"]):
                a.barh(yi, value * 100, left=left, color=HELD_COLORS[h], height=.72, edgecolor="white", linewidth=1)
                left += value * 100
            a.text(101.5, yi, f"{entry['share'] * 100:.0f}% · true {entry['p_true'] * 100:.0f}%", va="center",
                   fontsize=8, color="#4b5a6b")
        a.set_yticks(y, names)
        a.set_xlim(0, 100)
        a.set_title(SHORT_NAMES[kind] + (" (cards of that rank)" if kind in ("Pair", "Trips") else " (cards toward it)"),
                    fontsize=10)
        a.spines["left"].set_visible(False)
        a.tick_params(axis="y", length=0)
        a.set_xlabel("Share of these raises (%)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in HELD_COLORS]
    fig.legend(handles, ["0", "1", "2", "3", "4"], title="Cards P2 holds", ncol=5, frameon=False,
               loc="upper right", bbox_to_anchor=(.99, .99), fontsize=9, title_fontsize=9)
    fig.suptitle("How much of its raise P2 holds, after B's opening  ·  right: share of all raises, and how often "
                 "it is true", x=.02, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, .97, .86], w_pad=6)
    fig.savefig(SUPPORT_FIGURE, dpi=170)
    plt.close(fig)
    print(json.dumps({key: out[key] for key in ("overall", "attackers")}, indent=1))


if __name__ == "__main__":
    main()
