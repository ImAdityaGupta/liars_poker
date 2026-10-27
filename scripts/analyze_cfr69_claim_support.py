"""How much of each claim P1 holds when it opens, raises or calls: B, J, P22, M02, M07, M08, M10 and mu02.

Exact over the ordered deal distribution; P2's first reply is B, and first responses are weighted by M08's opening.
For a single-rank claim (high card, pair, trips, quads) "held" is the number of cards of that rank in P1's hand, so a
pair claim with three held means P1 holds trips. For two pair and full house it is the cards P1 holds toward the claim
(at most two per pair and three for the full house's trips). For a first-response call it is how much of P2's claim
P1 holds. Writes docs/figures/cfr69_nested_claim_support.json, an opening comparison figure, a support figure and a
figure of first-response calls. Nothing here trains or plays games.
"""
from __future__ import annotations

from itertools import combinations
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
from scripts.benchmark_cfr69_opening_rollouts import deal_distribution
from scripts.plot_cfr69_nested_m02_policy import COLORS, FAMILY_COLORS, SHORT_NAMES, claim_short, family_blocks, policy_rows

A = ROOT / "artifacts"
META = A / "cfr69_nested_meta_20261021"
SNAPSHOTS = {"M02": META / "solve_m02/snapshot_01000", "M07": META / "solve_m07/snapshot_02000",
             "M08": META / "solve_m08/snapshot_04000", "M10": META / "solve_m10/snapshot_06000",
             # mu02 keeps P1's first two decisions and then plays the frozen hybrid S1 suffix, not B; copied from the
             # mu VM's cfr69_mu_meta_20261026.
             "mu02": A / "cfr69_mu_meta_20261026/solve_mu02/snapshot_02000"}
OUTPUT = ROOT / "docs/figures/cfr69_nested_claim_support.json"
OPENING_FIGURE = ROOT / "docs/experiments/69_claim/cfr69_nested_m08_opening_comparison.png"
SUPPORT_FIGURE = ROOT / "docs/experiments/69_claim/cfr69_nested_claim_support.png"
CALL_FIGURE = ROOT / "docs/experiments/69_claim/cfr69_nested_call_support.png"
COLOR = {**COLORS, "P22": COLORS["P22→B"], "J": "#b07a1a"}
HELD_COLORS = ["#dde5f4", "#aebfe6", "#7d97d2", "#4c6fbf", "#2b4685"]  # 0-4 held, one hue light to dark
HAND_CLASSES = ("no pair", "one pair", "two pair", "trips", "quads")
RESPONDER = "M08"  # first-response roots are weighted by this policy's opening (M10's differs from it by about 2% total variation)


def requirements(rules, ranks: int) -> np.ndarray:
    """Cards of each rank the combined hands need for each claim."""
    req = np.zeros((len(rules.claims), ranks), dtype=int)
    for c, (kind, rank) in enumerate(rules.claims):
        if kind == "TwoPair":
            low, high = rules.two_pair_ranks[rank]
            req[c, [low - 1, high - 1]] = 2
        elif kind == "FullHouse":
            trip, pair = rules.full_house_ranks[rank]
            req[c, trip - 1], req[c, pair - 1] = 3, 2
        else:
            req[c, rank - 1] = {"RankHigh": 1, "Pair": 2, "Trips": 3, "Quads": 4}[kind]
    return req


def hand_class(row: np.ndarray) -> int:
    top = sorted(row, reverse=True)
    if top[0] == 4:
        return 4
    if top[0] == 3:
        return 3
    if top[0] == 2:
        return 2 if top[1] == 2 else 1
    return 0


def main() -> None:
    torch.set_num_threads(4)
    b, spec = load_policy(str(A / "cfr69_opening_rollout_bench_20261020/base_policy"))
    j, _ = load_policy(str(A / "cfr69_opening_rollout_bench_20261020/j_policy"))  # June production policy
    hands = possible_starting_hands(spec)
    n, k = len(hands), len(b.rules.claims)
    counts = b.encoder.encode_hands(hands, ())[:, :spec.ranks].astype(np.float32)
    held_counts = counts.astype(int)
    req = requirements(b.rules, spec.ranks)
    # The rule from env.py, checked against the evaluator's own truth table.
    truth = ((held_counts[None, :, None, :] + held_counts[None, None, :, :]) >= req[:, None, None, :]).all(-1)
    base = BatchedLimitedBestResponse(b, depth=1)
    assert np.array_equal(truth, np.stack([np.asarray(t, dtype=bool) for t in base.truth]))
    single = (req > 0).sum(1) == 1
    held = np.where(single[None], (held_counts[:, None, :] * (req[None] > 0)).sum(2),
                    np.minimum(held_counts[:, None, :], req[None]).sum(2))  # [hand, claim], 0-4
    made = (held_counts[:, None, :] >= req[None]).all(2)
    classes = np.array([hand_class(row) for row in held_counts])
    pairs, prob = deal_distribution(spec, hands)
    deal = np.zeros((n, n))
    deal[pairs[:, 0], pairs[:, 1]] = prob
    prior = deal.sum(1)
    p_true_prior = np.einsum("cij,ij->ic", truth.astype(float), deal / prior[:, None])
    blocks = family_blocks(b.rules.claims)
    pair_lo = next(lo for kind, lo, _ in blocks if kind == "Pair")
    trips_hi = next(hi for kind, _, hi in blocks if kind == "Trips")  # openings beyond trips are all under 1%
    roots = np.array(list(combinations(range(k), 2)), dtype=np.uint8)
    p2_first = policy_rows(b, 1, counts, np.arange(k, dtype=np.uint8)[:, None])

    no_history = np.empty((1, 0), dtype=np.uint8)
    opening = {"B": policy_rows(b, 0, counts, no_history)[0, :, 1:], "J": policy_rows(j, 0, counts, no_history)[0, :, 1:],
               "P22": np.load(A / "cfr69_meta_20261020/iteration_21/opening_policy.npy"),
               **{m: np.load(p / "opening.npy") for m, p in SNAPSHOTS.items()}}
    response = {"B": policy_rows(b, 0, counts, roots), "J": policy_rows(j, 0, counts, roots),
                **{m: np.load(p / "response.npy", mmap_mode="r") for m, p in SNAPSHOTS.items()}}

    def support(mass, true_mass):
        """Per family: share of the mass, P(true), made by own hand, and the held distribution."""
        total = mass.sum()
        out = {}
        for kind, lo, hi in blocks:
            m, t, h = mass[:, lo:hi], true_mass[:, lo:hi], held[:, lo:hi]
            share = m.sum()
            if share <= 0:
                continue
            out[kind] = {"share": float(share / total), "p_true": float(t.sum() / share),
                         "made_by_own_hand": float(m[made[:, lo:hi]].sum() / share),
                         "held": [float(m[h == c].sum() / share) for c in range(5)],
                         "p_true_by_held": [float(t[h == c].sum() / m[h == c].sum()) if m[h == c].sum() > 0 else None
                                            for c in range(5)]}
        return out

    out = {"opening": {}, "opening_by_hand_class": {}, "first_response": {}, "hand_class_prior": {}}
    for c, label in enumerate(HAND_CLASSES):
        out["hand_class_prior"][label] = float(prior[classes == c].sum())
    for name, rows in opening.items():
        w = prior[:, None] * rows
        out["opening"][name] = support(w, w * p_true_prior)
        pair_w, pair_held = w[:, pair_lo:pair_lo + spec.ranks], held[:, pair_lo:pair_lo + spec.ranks]
        # What each kind of hand opens, and how often its opening names a rank it holds two or more of.
        out["opening_by_hand_class"][name] = {
            label: {"families": {kind: float(w[classes == c, lo:hi].sum() / prior[classes == c].sum())
                                 for kind, lo, hi in blocks},
                    "made_by_own_hand": float(w[classes == c][made[classes == c]].sum() / prior[classes == c].sum()),
                    "p_true": float((w * p_true_prior)[classes == c].sum() / prior[classes == c].sum()),
                    "pair_held": [float(pair_w[classes == c][pair_held[classes == c] == h].sum() / pair_w[classes == c].sum())
                                  for h in range(5)]}
            for c, label in enumerate(HAND_CLASSES)}

    raise_mass = {name: np.zeros((n, k)) for name in response}
    raise_true = {name: np.zeros((n, k)) for name in response}
    call_mass = dict.fromkeys(response, 0.)
    reach = 0.
    # Calls, split by the family of P2's claim and by how many of its cards P1 holds.
    family_of = np.zeros(k, dtype=int)
    for f, (_, lo, hi) in enumerate(blocks):
        family_of[lo:hi] = f
    at_root = np.zeros((len(blocks), 5))
    claim_true_at_root = np.zeros((len(blocks), 5))
    calls = {name: np.zeros((len(blocks), 5)) for name in response}
    call_wins = {name: np.zeros((len(blocks), 5)) for name in response}
    for i, (c, r) in enumerate(roots):
        w = deal * opening[RESPONDER][:, c][:, None] * p2_first[c, :, r + 1][None, :]
        wh = w.sum(1)
        if wh.sum() < 1e-12:
            continue
        post = w / np.clip(wh[:, None], 1e-300, None)
        legal = np.arange(r + 1, k)
        p_true = np.einsum("aij,ij->ia", truth[legal].astype(float), post)
        reach += wh.sum()
        f, h = family_of[r], held[:, r]
        claim_true = (truth[r] * post).sum(1)  # P(P2's claim is true | P1's hand)
        np.add.at(at_root[f], h, wh)
        np.add.at(claim_true_at_root[f], h, wh * claim_true)
        for name in response:
            row = np.asarray(response[name][i], dtype=np.float64)
            m = wh[:, None] * row[:, 1:][:, legal]
            raise_mass[name][:, legal] += m
            raise_true[name][:, legal] += m * p_true
            call_mass[name] += float(wh @ row[:, 0])
            np.add.at(calls[name][f], h, wh * row[:, 0])
            np.add.at(call_wins[name][f], h, wh * row[:, 0] * (1 - claim_true))
    for name in response:
        out["first_response"][name] = {"call_rate": call_mass[name] / reach,
                                       "raise_p_true": float(raise_true[name].sum() / raise_mass[name].sum()),
                                       "families": support(raise_mass[name], raise_true[name])}
    out["first_response_reach"] = reach

    def ratio(a, b):
        return [float(x / y) if y > 1e-12 else None for x, y in zip(a, b)]

    out["first_response_call"] = {}
    for f, (kind, _, _) in enumerate(blocks):
        if at_root[f].sum() <= 0:
            continue
        entry = {"share_of_roots": float(at_root[f].sum() / reach),
                 "held_at_root": (at_root[f] / at_root[f].sum()).tolist(),
                 "claim_true_by_held": ratio(claim_true_at_root[f], at_root[f]), "policies": {}}
        for name in response:
            called, raised = calls[name][f], at_root[f] - calls[name][f]
            entry["policies"][name] = {
                "call_rate": float(called.sum() / at_root[f].sum()),
                "call_wins": float(call_wins[name][f].sum() / called.sum()) if called.sum() > 0 else None,
                "held_when_calling": (called / called.sum()).tolist(),
                "held_when_raising": (raised / raised.sum()).tolist(),
                "call_rate_by_held": ratio(called, at_root[f]),
                "call_wins_by_held": ratio(call_wins[name][f], called)}
        out["first_response_call"][kind] = entry
    OUTPUT.write_text(json.dumps(out, indent=1), encoding="utf-8")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold", "figure.facecolor": "white",
                         "axes.facecolor": "white", "savefig.facecolor": "white"})
    names = list(opening)
    marginal = {name: prior @ rows for name, rows in opening.items()}

    # Figure 1: opening claim families and exact claim probabilities.
    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(14, 8.4), gridspec_kw={"height_ratios": [1.05, 1.25]})
    x = np.arange(len(blocks))
    width = .8 / len(names)
    for offset, name in enumerate(names):
        shares = [marginal[name][lo:hi].sum() * 100 for _, lo, hi in blocks]
        ax0.bar(x + (offset - (len(names) - 1) / 2) * width, shares, width=width * .92, color=COLOR[name], label=name)
    ax0.set_xticks(x, [SHORT_NAMES[kind] for kind, _, _ in blocks])
    ax0.set_ylabel("Opening probability (%)")
    ax0.set_title("Where P1 opens: claim-family mass")
    ax0.grid(axis="y", alpha=.15)
    ax0.set_axisbelow(True)
    ax0.legend(ncol=len(names), frameon=False, loc="upper right")
    for i, (kind, lo, hi) in enumerate(b for b in blocks if b[1] < trips_hi):
        ax1.axvspan(lo - .5, hi - .5, color=FAMILY_COLORS[kind], alpha=.055)
        if i:
            ax1.axvline(lo - .5, color="#aab3be", linewidth=.8, linestyle="--")
        ax1.text((lo + hi - 1) / 2, 1.02, SHORT_NAMES[kind], ha="center", va="bottom", fontsize=8.5,
                 color="#4b5a6b", transform=ax1.get_xaxis_transform())
    for name in names:
        ax1.plot(np.arange(k), marginal[name] * 100, color=COLOR[name], linewidth=2.1, alpha=.9, label=name)
    ax1.set_xlim(-.5, trips_hi - .5)
    ax1.set_ylim(bottom=0)
    ax1.set_xticks(range(trips_hi), [claim_short(b.rules, i) for i in range(trips_hi)], rotation=90, fontsize=8)
    ax1.set_xlabel("Opening claim, high card to trips  (5h = high 5, 55 = pair of 5s, 6655 = two pair, 555 = trips; "
                   "full houses and quads are under 1% for every policy)")
    ax1.set_ylabel("Opening probability (%)")
    ax1.set_title("Exact claim probabilities", pad=27)
    ax1.grid(axis="y", alpha=.15)
    fig.suptitle("69-claim opening policies  ·  exact deal-weighted marginals", x=.05, ha="left",
                 fontsize=16, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, .96], h_pad=3)
    fig.savefig(OPENING_FIGURE, dpi=190)
    plt.close(fig)

    # Figure 2: cards held toward the claim, by family, for openings and first-response raises.
    rows_spec = [("Opening", out["opening"], names, ("RankHigh", "Pair", "TwoPair", "Trips")),
                 (f"First-response raise (at {RESPONDER}'s roots)", {m: v["families"] for m, v in out["first_response"].items()},
                  list(response), ("Pair", "TwoPair", "Trips", "FullHouse"))]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.6), sharex=True)
    for row, (label, data, policies, families) in enumerate(rows_spec):
        for col, kind in enumerate(families):
            a = axes[row, col]
            y = np.arange(len(policies))[::-1]
            for yi, name in zip(y, policies):
                entry = data[name].get(kind)
                if entry is None:
                    continue
                left = 0.
                for c, value in enumerate(entry["held"]):
                    a.barh(yi, value * 100, left=left, color=HELD_COLORS[c], height=.72, edgecolor="white", linewidth=1)
                    left += value * 100
                a.text(101.5, yi, f"{entry['share'] * 100:.1f}% · true {entry['p_true'] * 100:.0f}%", va="center",
                       fontsize=8, color="#4b5a6b")
            a.set_yticks(y, policies)
            a.set_xlim(0, 100)
            a.set_title(SHORT_NAMES[kind] + (" (cards of that rank)" if kind in ("RankHigh", "Pair", "Trips") else
                                             " (cards toward it)"), fontsize=10)
            a.spines["left"].set_visible(False)
            a.tick_params(axis="y", length=0)
            if row == 1:
                a.set_xlabel("Share of these claims (%)")
        axes[row, 0].annotate(label, xy=(0, 1.13), xycoords="axes fraction", fontsize=11.5, fontweight="bold",
                              color="#1f2933")
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in HELD_COLORS]
    fig.legend(handles, ["0", "1", "2", "3", "4"], title="Cards P1 holds", ncol=5, frameon=False,
               loc="upper right", bbox_to_anchor=(.99, .995), fontsize=9, title_fontsize=9)
    fig.suptitle("How much of its claim P1 holds  ·  right: share of all openings / raises, and how often it is true",
                 x=.02, ha="left", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, .97, .93], h_pad=3.5, w_pad=6)
    fig.savefig(SUPPORT_FIGURE, dpi=170)
    plt.close(fig)
    # Figure 3: when P1 calls P2's claim, how much of that claim P1 holds, and how often it calls by cards held.
    call = out["first_response_call"]
    kinds = sorted(sorted(call, key=lambda kind: -call[kind]["share_of_roots"])[:4],
                   key=lambda kind: [kind for kind, _, _ in blocks].index(kind))
    policies = list(response)
    fig, axes = plt.subplots(2, len(kinds), figsize=(16, 8.4))
    for col, kind in enumerate(kinds):
        entry = call[kind]
        a = axes[0, col]
        y = np.arange(len(policies))[::-1]
        for yi, name in zip(y, policies):
            pol = entry["policies"][name]
            left = 0.
            for c, value in enumerate(pol["held_when_calling"]):
                a.barh(yi, value * 100, left=left, color=HELD_COLORS[c], height=.72, edgecolor="white", linewidth=1)
                left += value * 100
            a.text(102, yi, f"{pol['call_rate'] * 100:.0f}% · {pol['call_wins'] * 100:.0f}%",
                   va="center", fontsize=8, color="#4b5a6b")
        a.set_yticks(y, policies)
        a.set_xlim(0, 100)
        a.set_xlabel("Share of calls (%)")
        a.spines["left"].set_visible(False)
        a.tick_params(axis="y", length=0)
        a.set_title(f"P2 claimed {SHORT_NAMES[kind].lower()}  ({entry['share_of_roots'] * 100:.0f}% of roots)", fontsize=10)
        a = axes[1, col]
        shown = [c for c in range(5) if entry["held_at_root"][c] >= .005]
        for name in policies:
            a.plot(shown, [entry["policies"][name]["call_rate_by_held"][c] * 100 for c in shown], color=COLOR[name],
                   linewidth=2, marker="o", markersize=5, label=name)
        a.plot(shown, [(1 - entry["claim_true_by_held"][c]) * 100 for c in shown], color="#1f2933", linewidth=1.2,
               linestyle="--", label="P2's claim false")
        a.set_xticks(shown)
        a.set_ylim(0, 100)
        a.set_xlabel("Cards of P2's claim P1 holds")
        a.grid(axis="y", alpha=.15)
        if col == 0:
            a.set_ylabel("Probability (%)")
    axes[1, -1].legend(frameon=False, fontsize=8.5, loc="center left", bbox_to_anchor=(1.02, .5))
    fig.subplots_adjust(left=.05, right=.9, top=.82, bottom=.07, wspace=.5, hspace=.5)
    fig.text(.02, axes[0, 0].get_position().y1 + .065, "When P1 calls: cards of P2's claim it holds  "
             "(right of each bar: call rate · how often the call wins)", fontsize=11.5, fontweight="bold",
             color="#1f2933")
    fig.text(.02, axes[1, 0].get_position().y1 + .035, "Call rate by cards held  (dashed: how often P2's claim is false)",
             fontsize=11.5, fontweight="bold", color="#1f2933")
    fig.legend(handles, ["0", "1", "2", "3", "4"], title="Cards P1 holds", ncol=5, frameon=False,
               loc="upper right", bbox_to_anchor=(.99, .995), fontsize=9, title_fontsize=9)
    fig.suptitle(f"First-response calls at {RESPONDER}'s roots, by the claim P2 just made",
                 x=.02, ha="left", fontsize=13.5, fontweight="bold")
    fig.savefig(CALL_FIGURE, dpi=170)
    plt.close(fig)
    OUTPUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["first_response_call"], indent=1))


if __name__ == "__main__":
    main()
