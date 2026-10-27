"""How P1's first response depends on its opening and P2's raise: B, J, M02, M07, M08, M10 and mu02.

Exact over the ordered deal distribution. Roots are weighted by M08's opening and B's reply as P2, the same weighting
as analyze_cfr69_claim_support.py. Also records how B and J, playing P2, reply to each family of M08's openings.
Writes docs/figures/cfr69_nested_first_response_shape.json and a figure. Nothing here trains or plays games.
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

from liars_poker.core import possible_starting_hands
from liars_poker.serialization import load_policy
from scripts.analyze_cfr69_claim_support import COLOR, RESPONDER, SNAPSHOTS
from scripts.benchmark_cfr69_opening_rollouts import deal_distribution
from scripts.plot_cfr69_nested_m02_policy import FAMILY_COLORS, SHORT_NAMES, claim_short, family_blocks, policy_rows

A = ROOT / "artifacts"
OUTPUT = ROOT / "docs/figures/cfr69_nested_first_response_shape.json"
FIGURE = ROOT / "docs/experiments/69_claim/cfr69_nested_first_response_shape.png"
CALL_COLOR = "#c9ced6"
TOP_ROOTS = 12


def main() -> None:
    torch.set_num_threads(4)
    b, spec = load_policy(str(A / "cfr69_opening_rollout_bench_20261020/base_policy"))
    j, _ = load_policy(str(A / "cfr69_opening_rollout_bench_20261020/j_policy"))  # June production policy
    hands = possible_starting_hands(spec)
    n, k = len(hands), len(b.rules.claims)
    counts = b.encoder.encode_hands(hands, ())[:, :spec.ranks].astype(np.float32)
    pairs, prob = deal_distribution(spec, hands)
    deal = np.zeros((n, n))
    deal[pairs[:, 0], pairs[:, 1]] = prob
    blocks = family_blocks(b.rules.claims)
    kinds = [kind for kind, _, _ in blocks]
    family_of = np.zeros(k, dtype=int)
    for f, (_, lo, hi) in enumerate(blocks):
        family_of[lo:hi] = f
    roots = np.array(list(combinations(range(k), 2)), dtype=np.uint8)
    first = np.arange(k, dtype=np.uint8)[:, None]
    p2_reply = {"B": policy_rows(b, 1, counts, first), "J": policy_rows(j, 1, counts, first)}  # [opening, h2, call+claims]
    opening = np.load(SNAPSHOTS[RESPONDER] / "opening.npy")
    response = {"B": policy_rows(b, 0, counts, roots), "J": policy_rows(j, 0, counts, roots),
                **{m: np.load(p / "response.npy", mmap_mode="r") for m, p in SNAPSHOTS.items()}}

    def shape(call, raises, jump, total):
        """Call rate, raise share by family, and mean jump of the raises."""
        raised = raises.sum()
        return {"call_rate": float(call / total), "raise_rate": float(raised / total),
                "raise_family_of_raises": {kinds[f]: float(raises[f] / raised) for f in range(len(blocks)) if raises[f] > 0},
                "mean_raise_jump_claims": float(jump / raised) if raised > 0 else None}

    # How P2 replies to each family of M08's openings.
    out = {"p2_reply_to_m08_openings": {}, "first_response_by_root_type": {}, "top_roots": []}
    for name, rows in p2_reply.items():
        call, raises, jump, total = np.zeros(len(blocks)), np.zeros((len(blocks), len(blocks))), np.zeros(len(blocks)), np.zeros(len(blocks))
        for c in range(k):
            w2 = (deal * opening[:, c][:, None]).sum(0)  # P2's hand weight, given P1 opened c
            if w2.sum() < 1e-12:
                continue
            fo = family_of[c]
            legal = np.arange(c + 1, k)
            m = w2 @ rows[c][:, 1:][:, legal]
            total[fo] += w2.sum()
            call[fo] += w2 @ rows[c][:, 0]
            np.add.at(raises[fo], family_of[legal], m)
            jump[fo] += m @ (legal - c)
        out["p2_reply_to_m08_openings"][name] = {
            kinds[f]: {"share_of_openings": float(total[f] / total.sum()), **shape(call[f], raises[f], jump[f], total[f])}
            for f in range(len(blocks)) if total[f] > 0}

    # P1's first response, grouped by (opening family, P2's claim family).
    groups = {}
    per_root = []
    reach = 0.
    for i, (c, r) in enumerate(roots):
        wh = (deal * opening[:, c][:, None] * p2_reply["B"][c, :, r + 1][None, :]).sum(1)
        if wh.sum() < 1e-12:
            continue
        reach += wh.sum()
        key = (family_of[c], family_of[r])
        g = groups.setdefault(key, {"reach": 0., **{name: [0., np.zeros(len(blocks)), 0.] for name in response}})
        g["reach"] += wh.sum()
        legal = np.arange(r + 1, k)
        root = {"root": f"{claim_short(b.rules, c)} → {claim_short(b.rules, r)}", "reach": float(wh.sum()), "policies": {}}
        for name in response:
            row = np.asarray(response[name][i], dtype=np.float64)
            m = wh @ row[:, 1:][:, legal]
            raises = np.zeros(len(blocks))
            np.add.at(raises, family_of[legal], m)
            g[name][0] += wh @ row[:, 0]
            g[name][1] += raises
            g[name][2] += m @ (legal - r)
            root["policies"][name] = shape(wh @ row[:, 0], raises, m @ (legal - r), wh.sum())
            # The single most likely raise at this root.
            if len(legal):
                top = int(np.argmax(m))
                root["policies"][name]["top_raise"] = [claim_short(b.rules, int(legal[top])), float(m[top] / wh.sum())]
        per_root.append(root)
    for (fo, fr), g in sorted(groups.items(), key=lambda item: -item[1]["reach"]):
        out["first_response_by_root_type"][f"{kinds[fo]} → {kinds[fr]}"] = {
            "share_of_roots": float(g["reach"] / reach),
            "policies": {name: shape(*g[name], g["reach"]) for name in response}}
    for root in sorted(per_root, key=lambda row: -row["reach"])[:TOP_ROOTS]:
        root["share_of_roots"] = root.pop("reach") / reach
        out["top_roots"].append(root)
    out["first_response_reach"] = reach
    OUTPUT.write_text(json.dumps(out, indent=1), encoding="utf-8")

    # Figure: P2's reply to each opening family, then P1's response by root type; bars split call / raise family.
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold", "figure.facecolor": "white",
                         "axes.facecolor": "white", "savefig.facecolor": "white"})
    top_kinds = ("Pair", "TwoPair", "Trips")
    root_types = [key for key, g in out["first_response_by_root_type"].items()
                  if g["share_of_roots"] >= .01 and not key.startswith("RankHigh")]
    fig = plt.figure(figsize=(17, 8.6))
    grid = fig.add_gridspec(2, len(root_types), height_ratios=[.55, 1], hspace=.75, wspace=.45,
                            left=.04, right=.98, top=.83, bottom=.1)

    def bars(a, entries, labels):
        y = np.arange(len(labels))[::-1]
        for yi, entry in zip(y, entries):
            left = entry["call_rate"] * 100
            a.barh(yi, left, color=CALL_COLOR, height=.72, edgecolor="white", linewidth=1)
            for kind in kinds:
                value = entry["raise_family_of_raises"].get(kind, 0.) * entry["raise_rate"] * 100
                if value > 0:
                    a.barh(yi, value, left=left, color=FAMILY_COLORS[kind], height=.72, edgecolor="white", linewidth=1)
                    left += value
            if entry["mean_raise_jump_claims"] is not None:
                a.text(102, yi, f"{entry['mean_raise_jump_claims']:.0f}", va="center", fontsize=8.5, color="#4b5a6b")
        a.set_yticks(y, labels)
        a.set_xlim(0, 100)
        a.spines["left"].set_visible(False)
        a.tick_params(axis="y", length=0)

    for col, kind in enumerate(top_kinds):
        a = fig.add_subplot(grid[0, col])
        entries = [out["p2_reply_to_m08_openings"][name][kind] for name in p2_reply]
        bars(a, entries, [f"{name} as P2" for name in p2_reply])
        share = out["p2_reply_to_m08_openings"]["B"][kind]["share_of_openings"]
        a.set_title(f"After a {SHORT_NAMES[kind].lower()} opening ({share * 100:.0f}% of {RESPONDER}'s)", fontsize=10)
        a.set_xlabel("Share of P2's replies (%)")
    for col, key in enumerate(root_types):
        a = fig.add_subplot(grid[1, col])
        g = out["first_response_by_root_type"][key]
        bars(a, [g["policies"][name] for name in response], list(response))
        opened, claimed = key.split(" → ")
        a.set_title(f"{SHORT_NAMES[opened]} → {SHORT_NAMES[claimed].lower()}\n{g['share_of_roots'] * 100:.0f}% of roots",
                    fontsize=10)
        a.set_xlabel("Share of P1's responses (%)")
    fig.text(.02, .9, f"P2's reply to {RESPONDER}'s opening, by opening family", fontsize=11.5, fontweight="bold",
             color="#1f2933")
    fig.text(.02, .545, f"P1's first response, by its opening → P2's raise (roots weighted by {RESPONDER}'s opening "
             "and B's reply)", fontsize=11.5, fontweight="bold", color="#1f2933")
    shown = [kind for kind in kinds if kind != "RankHigh"]  # no raise in these panels is to a high card
    handles = [plt.Rectangle((0, 0), 1, 1, color=CALL_COLOR)] + [
        plt.Rectangle((0, 0), 1, 1, color=FAMILY_COLORS[kind]) for kind in shown]
    key = fig.add_subplot(grid[0, len(top_kinds):])
    key.axis("off")
    key.legend(handles, ["Call"] + [f"Raise to {SHORT_NAMES[kind].lower()}" for kind in shown], ncol=2,
               frameon=False, loc="center", fontsize=9.5)
    fig.suptitle("How the policies respond to each opening  ·  numbers on the right: mean raise jump (claims)",
                 x=.02, ha="left", fontsize=13.5, fontweight="bold")
    fig.savefig(FIGURE, dpi=170)
    plt.close(fig)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
