"""How P1's opening and first response change across nested meta iterations M01-M10, with B, J and P22 as references.

Exact over the ordered deal distribution; P2's first reply is B. Reads the saved snapshots and the per-iteration
evaluation metrics, writes docs/figures/cfr69_nested_meta_trajectory.json and a trajectory figure. Nothing here trains
or plays games.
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
from scripts.analyze_cfr69_nested_m02_behaviour import bits, tv
from scripts.benchmark_cfr69_opening_rollouts import deal_distribution
from scripts.plot_cfr69_nested_m02_policy import claim_short, family_blocks, policy_rows

A = ROOT / "artifacts"
META = A / "cfr69_nested_meta_20261021"
SNAPSHOTS = {"M01": META / "solve/snapshot_01000", "M02": META / "solve_m02/snapshot_01000",
             **{f"M0{i}": META / f"solve_m0{i}/snapshot_02000" for i in range(3, 8)},
             "M08": META / "solve_m08/snapshot_04000", "M09": META / "solve_m09/snapshot_05000",
             "M10": META / "solve_m10/snapshot_06000"}
# M08 ran 4,000 updates; its 2,000-update snapshot separates more updates from the extra responder.
EXTRA = {"M08@2000": META / "solve_m08/snapshot_02000"}
METRICS = {"M01": META / "evaluation/metrics.json",
           **{f"M0{i}": META / f"metrics_m02_m07/m0{i}.json" for i in range(2, 9)},
           "M09": META / "evaluation_m09/metrics.json", "M10": META / "evaluation_m10/metrics.json"}
SWEEP = META / "sweep_20261026/trend.json"  # 8-replicate scores of every saved snapshot, M01-M10
SWEEP_FIGURE = ROOT / "docs/experiments/69_claim/cfr69_nested_meta_sweep.png"
# M01's 64-replicate corrected depth-one score (the saved metrics.json holds an earlier 8-replicate run).
M01_FRESH = (0.446693, (0.445436, 0.447951))
OUTPUT = ROOT / "docs/figures/cfr69_nested_meta_trajectory.json"
FIGURE = ROOT / "docs/experiments/69_claim/cfr69_nested_meta_trajectory.png"
SERIES = "#4c6fbf"  # one hue for the M sequence; references in neutral and teal
REFERENCE = {"B": "#68788b", "J": "#b07a1a", "P22": "#087f8c"}


def main() -> None:
    torch.set_num_threads(4)
    b, spec = load_policy(str(A / "cfr69_opening_rollout_bench_20261020/base_policy"))
    hands = possible_starting_hands(spec)
    base = BatchedLimitedBestResponse(b, depth=1)
    n, k = len(hands), len(b.rules.claims)
    truth = np.stack([np.asarray(t, dtype=bool) for t in base.truth])  # [claim, h1, h2]
    counts = b.encoder.encode_hands(hands, ())[:, :spec.ranks].astype(np.float32)
    pairs, prob = deal_distribution(spec, hands)
    deal = np.zeros((n, n))
    deal[pairs[:, 0], pairs[:, 1]] = prob
    prior = deal.sum(1)
    p_true_prior = np.einsum("cij,ij->ic", truth.astype(float), deal / prior[:, None])
    blocks = family_blocks(b.rules.claims)
    family = np.zeros(k, dtype=int)
    for j, (_, lo, hi) in enumerate(blocks):
        family[lo:hi] = j
    roots = np.array(list(combinations(range(k), 2)), dtype=np.uint8)
    response_b = policy_rows(b, 0, counts, roots)
    p2_first = policy_rows(b, 1, counts, np.arange(k, dtype=np.uint8)[:, None])
    j, _ = load_policy(str(A / "cfr69_opening_rollout_bench_20261020/j_policy"))  # June production policy

    opening = {"B": policy_rows(b, 0, counts, np.empty((1, 0), dtype=np.uint8))[0, :, 1:],
               "J": policy_rows(j, 0, counts, np.empty((1, 0), dtype=np.uint8))[0, :, 1:],
               "P22": np.load(A / "cfr69_meta_20261020/iteration_21/opening_policy.npy"),
               **{m: np.load(p / "opening.npy") for m, p in {**SNAPSHOTS, **EXTRA}.items()}}
    response = {"B": response_b, "J": policy_rows(j, 0, counts, roots), "P22": response_b,
                **{m: np.load(p / "response.npy", mmap_mode="r") for m, p in {**SNAPSHOTS, **EXTRA}.items()}}
    names = list(opening)
    root_weight = {}  # [root, h1] P1 reach of each first-response root under each opening

    def weights(opener):
        if opener not in root_weight:
            root_weight[opener] = np.stack([(deal * opening[opener][:, c][:, None] * p2_first[c, :, r + 1][None, :]).sum(1)
                                            for c, r in roots])
        return root_weight[opener]

    def response_stats(policy, opener):
        acc = dict(reach=0., call=0., raise_true=0., jump=0., bits=0.)
        w_all = weights(opener)
        for i, (c, r) in enumerate(roots):
            wh = w_all[i]
            if wh.sum() < 1e-12:
                continue
            w = deal * opening[opener][:, c][:, None] * p2_first[c, :, r + 1][None, :]
            post = w / np.clip(wh[:, None], 1e-300, None)
            row = np.asarray(response[policy][i], dtype=np.float64)
            legal = np.arange(r + 1, k)
            raises = row[:, 1:][:, legal]
            acc["reach"] += wh.sum()
            acc["call"] += wh @ row[:, 0]
            acc["raise_true"] += wh @ (raises * np.einsum("aij,ij->ia", truth[legal].astype(float), post)).sum(1)
            acc["jump"] += wh @ (raises * (legal - r)[None]).sum(1)
            acc["bits"] += wh.sum() * bits(wh, row)
        raised = acc["reach"] - acc["call"]
        return {"reach": acc["reach"], "call_rate": acc["call"] / acc["reach"],
                "raise_p_true": acc["raise_true"] / raised, "mean_raise_jump_claims": acc["jump"] / raised,
                "hand_information_bits": acc["bits"] / acc["reach"]}

    def response_tv(x, y, opener):
        acc = dict(claim=0., family=0., reach=0.)
        w_all = weights(opener)
        for i in range(len(roots)):
            wh = w_all[i]
            if wh.sum() < 1e-12:
                continue
            p, q = np.asarray(response[x][i], np.float64), np.asarray(response[y][i], np.float64)
            fp = np.column_stack([p[:, 0]] + [p[:, 1:][:, family == j].sum(1) for j in range(len(blocks))])
            fq = np.column_stack([q[:, 0]] + [q[:, 1:][:, family == j].sum(1) for j in range(len(blocks))])
            acc["claim"] += tv(p, q, wh)
            acc["family"] += tv(fp, fq, wh)
            acc["reach"] += wh.sum()
        return {"claim": acc["claim"] / acc["reach"], "family_and_call": acc["family"] / acc["reach"]}

    out = {"opening": {}, "first_response_own_reach": {}, "first_response_m07_reach": {}, "m08_split": {},
           "consecutive_tv": {}, "tv_vs_m07": {}, "opening_pair_holding": {}, "scores": {}}
    pair_lo = next(lo for kind, lo, _ in blocks if kind == "Pair")  # pair claims in rank order
    for name, rows in opening.items():
        w = prior[:, None] * rows
        out["opening"][name] = {
            "p_true_given_own_hand": float((w * p_true_prior).sum()),
            "hand_information_bits": bits(prior, rows),
            "family_shares": {kind: float(w[:, lo:hi].sum()) for kind, lo, hi in blocks},
            "claims": {claim_short(b.rules, c): float(w[:, c].sum()) for c in range(27)}}
        out["first_response_own_reach"][name] = response_stats(name, name)
        # Pair openings by how many cards of the named rank P1 holds, and how unpaired hands open.
        pm = w[:, pair_lo:pair_lo + spec.ranks]
        unpaired = counts.max(1) < 2
        out["opening_pair_holding"][name] = {
            **{f"pair_rank_held_{label}": float((pm * mask).sum() / pm.sum())
               for label, mask in (("0", counts == 0), ("1", counts == 1), ("2plus", counts >= 2))},
            "unpaired_hands_open_high": float(w[unpaired, :pair_lo].sum() / prior[unpaired].sum())}
        print(name, json.dumps(out["first_response_own_reach"][name]), flush=True)
    for name in ("B", "J", "M02", "M07"):
        out["first_response_m07_reach"][name] = response_stats(name, "M07")
    sequence = [m for m in names if m in SNAPSHOTS]
    for x, y in zip(sequence, sequence[1:]):
        out["consecutive_tv"][f"{x}-{y}"] = {"opening": tv(opening[x], opening[y], prior), "response": response_tv(x, y, y)}
    for x in ("B", "J", "P22", "M02", "M03", "M06"):
        out["tv_vs_m07"][x] = {"opening": tv(opening[x], opening["M07"], prior),
                               **({"response": response_tv(x, "M07", "M07")} if x != "P22" else {})}
    # Equal-update comparison and within-solve drift for M08.
    out["m08_split"] = {f"{x}-{y}": {"opening": tv(opening[x], opening[y], prior), "response": response_tv(x, y, y)}
                        for x, y in (("M07", "M08@2000"), ("M08@2000", "M08"), ("M07", "M08"), ("M02", "M08"))}
    for name in ("M08", "M08@2000", "M09", "M10"):
        out["first_response_m07_reach"][name] = response_stats(name, "M07")
    # M09 and M10 kept extending the solve (5,000 and 6,000 updates); how far did they move from M08?
    out["late_tv"] = {f"{x}-{y}": {"opening": tv(opening[x], opening[y], prior), "response": response_tv(x, y, y)}
                      for x, y in (("M08", "M10"), ("M02", "M10"))}

    for m, path in METRICS.items():
        d = json.loads(path.read_text(encoding="utf-8"))
        fresh = M01_FRESH if m == "M01" else (d["fresh_d1"]["p1_win"], tuple(d["fresh_d1"]["p1_win_ci95"]))
        out["scores"][m] = {"fresh_d1": fresh[0], "fresh_d1_ci95": fresh[1],
                            **{f"gain_vs_{o}": d["fixed"][o]["paired_gain"] for o in ("B", "J")},
                            **{f"gain_vs_{o}_ci95": d["fixed"][o]["paired_gain_ci95"] for o in ("B", "J")},
                            "vs_always_call": d["fixed"]["always_call"]["nested_p1_win"]}
    out["families"] = [kind for kind, _, _ in blocks]
    OUTPUT.write_text(json.dumps(out, indent=1), encoding="utf-8")

    # Figure: scores, behaviour and step size along the M sequence, with B and P22 as references.
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.titleweight": "bold"})
    x = np.arange(len(sequence))
    fig, ax = plt.subplots(2, 3, figsize=(15.5, 8.2))
    s = out["scores"]

    def series(a, values, title, ylabel, refs=None, err=None):
        if err is not None:
            a.errorbar(x, values, yerr=err, color=SERIES, linewidth=2, marker="o", markersize=6, capsize=3)
        else:
            a.plot(x, values, color=SERIES, linewidth=2, marker="o", markersize=6)
        for ref, value in (refs or {}).items():
            a.axhline(value, color=REFERENCE[ref], linewidth=1.3, linestyle="--")
            a.text(len(x) - .6, value, ref, color="#4b5a6b", fontsize=8.5, va="bottom", ha="right")
        a.set_xticks(x, sequence)
        a.set_title(title)
        a.set_ylabel(ylabel)
        a.grid(axis="y", alpha=.15)

    fresh = np.array([s[m]["fresh_d1"] for m in sequence]) * 100
    lo = fresh - np.array([s[m]["fresh_d1_ci95"][0] for m in sequence]) * 100
    hi = np.array([s[m]["fresh_d1_ci95"][1] for m in sequence]) * 100 - fresh
    series(ax[0, 0], fresh, "P1 wins vs its own fresh depth-one responder", "P1 win (%)",
           {"B": 45.7154, "P22": 45.9225}, err=[lo, hi])
    for o, style in (("B", "-"), ("J", ":")):
        g = np.array([s[m][f"gain_vs_{o}"] for m in sequence]) * 100
        ci = np.array([s[m][f"gain_vs_{o}_ci95"] for m in sequence]) * 100
        ax[0, 1].errorbar(x, g, yerr=[g - ci[:, 0], ci[:, 1] - g], color=SERIES, linestyle=style,
                          marker="o" if o == "B" else "s", markersize=6, capsize=3, linewidth=2)
        ax[0, 1].text(x[-1] + .15, g[-1], f"vs fixed {o}", va="center", fontsize=9, color="#4b5a6b")
    ax[0, 1].axhline(0, color="#68788b", linewidth=1, linestyle="--")
    ax[0, 1].text(-.3, 0, "pure B", color="#4b5a6b", fontsize=8.5, va="bottom")
    ax[0, 1].set_xticks(x, sequence)
    ax[0, 1].set_xlim(-.4, len(x) + .5)
    ax[0, 1].set_title("Paired gain over pure B vs fixed opponents")
    ax[0, 1].set_ylabel("Percentage points")
    ax[0, 1].grid(axis="y", alpha=.15)
    series(ax[0, 2], [s[m]["vs_always_call"] * 100 for m in sequence],
           "Opening claim true (P1 wins vs always-call)", "Percent",
           {"B": out["opening"]["B"]["p_true_given_own_hand"] * 100,
            "J": out["opening"]["J"]["p_true_given_own_hand"] * 100,
            "P22": out["opening"]["P22"]["p_true_given_own_hand"] * 100})
    own = out["first_response_own_reach"]
    series(ax[1, 0], [own[m]["raise_p_true"] for m in sequence], "First response: P(raise is true)",
           "Probability", {"B": own["B"]["raise_p_true"], "J": own["J"]["raise_p_true"]})
    series(ax[1, 1], [own[m]["hand_information_bits"] for m in sequence], "First response: hand information",
           "Bits", {"B": own["B"]["hand_information_bits"], "J": own["J"]["hand_information_bits"]})
    steps = out["consecutive_tv"]
    ax[1, 2].plot(x[1:], [steps[f"{a}-{c}"]["opening"] * 100 for a, c in zip(sequence, sequence[1:])],
                  color=SERIES, marker="o", linewidth=2, label="opening")
    ax[1, 2].plot(x[1:], [steps[f"{a}-{c}"]["response"]["claim"] * 100 for a, c in zip(sequence, sequence[1:])],
                  color=SERIES, marker="s", linewidth=2, linestyle=":", label="first response")
    ax[1, 2].set_xticks(x, sequence)
    ax[1, 2].set_title("Change from the previous iteration")
    ax[1, 2].set_ylabel("Total variation (%)")
    ax[1, 2].set_ylim(bottom=0)
    ax[1, 2].legend(frameon=False)
    ax[1, 2].grid(axis="y", alpha=.15)
    fig.suptitle("69-claim nested meta iterations M01–M10  ·  P1 opening and first response, P1 follows B afterwards",
                 x=.04, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, .95], h_pad=2.5, w_pad=2.5)
    fig.savefig(FIGURE, dpi=170, facecolor="white")
    # Figure: the 8-replicate score of every saved snapshot within each solve.
    sweep = json.loads(SWEEP.read_text(encoding="utf-8"))["points"]
    out["sweep"] = sweep
    fig, a = plt.subplots(figsize=(10.5, 5.6))
    shades = plt.get_cmap("Blues")(np.linspace(.35, 1, 10))
    for meta in range(1, 11):
        pts = [p for p in sweep if p["meta_iteration"] == meta]
        u = [p["cfr_iteration"] for p in pts]
        a.plot(u, [p["p1_win"] * 100 for p in pts], color=shades[meta - 1], linewidth=2, marker="o", markersize=4)
        if meta in (1, 2, 3, 8, 9, 10):  # M04-M07 end on top of each other; label them once
            if meta in (8, 9):  # later solves continue through these end points; label above them
                a.text(u[-1], pts[-1]["p1_win"] * 100 + .12, f"M{meta:02d}", ha="center", va="bottom", fontsize=9,
                       color="#4b5a6b")
            else:
                a.text(u[-1] + 60, pts[-1]["p1_win"] * 100, f"M{meta:02d}", va="center", fontsize=9, color="#4b5a6b")
    a.text(2040, 48.95, "M04–M07", va="bottom", fontsize=9, color="#4b5a6b")
    a.axhline(45.7154, color=REFERENCE["B"], linewidth=1.3, linestyle="--")
    a.text(60, 45.75, "pure B", fontsize=8.5, color="#4b5a6b", va="bottom")
    a.set_xlabel("CFR+ updates within the solve")
    a.set_ylabel("P1 win vs own fresh depth-one responder (%)")
    a.set_title("Every solve restarts: score of each saved snapshot", loc="left")
    a.text(1, -.13, "Points: 8 replicates of 8,192 games (95% interval typically ±0.4 points); final points: 64 replicates.",
           transform=a.transAxes, ha="right", fontsize=8, color="#4b5a6b")
    a.grid(alpha=.15)
    fig.tight_layout()
    fig.savefig(SWEEP_FIGURE, dpi=170, facecolor="white")
    OUTPUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({key: out[key] for key in ("consecutive_tv", "m08_split", "late_tv", "first_response_m07_reach", "scores")},
                     indent=1))


if __name__ == "__main__":
    main()
