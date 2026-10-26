"""Behavioural summaries of B, J, P22, M01 and M02 openings and first responses.

Exact over the ordered deal distribution; P2's first reply is B. Writes
docs/figures/cfr69_nested_m02_behaviour.json. Nothing here trains or plays games.
"""
from __future__ import annotations

from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse
from liars_poker.core import possible_starting_hands
from liars_poker.serialization import load_policy
from scripts.benchmark_cfr69_opening_rollouts import deal_distribution
from scripts.plot_cfr69_nested_m02_policy import claim_short, family_blocks, policy_rows

A = ROOT / "artifacts"
META = A / "cfr69_nested_meta_20261021"
OUTPUT = ROOT / "docs/figures/cfr69_nested_m02_behaviour.json"


def tv(p, q, w):
    return float(w @ (np.abs(p - q).sum(1) / 2))


def bits(weights, rows):
    """Mutual information (bits) between P1's hand and its action, hands weighted by reach."""
    ph = weights / weights.sum()
    pa = ph @ rows
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = rows * np.log2(np.where(rows > 0, rows / np.where(pa > 0, pa, 1)[None], 1))
    return float(ph @ np.nan_to_num(terms).sum(1))


def main() -> None:
    torch.set_num_threads(4)
    b, spec = load_policy(str(A / "cfr69_opening_rollout_bench_20261020/base_policy"))
    hands = possible_starting_hands(spec)
    base = BatchedLimitedBestResponse(b, depth=1)
    assert list(base.hands) == list(hands)
    n, k = len(hands), len(b.rules.claims)
    truth = np.stack([np.asarray(t, dtype=bool) for t in base.truth])  # [claim, h1, h2]
    counts = b.encoder.encode_hands(hands, ())[:, :spec.ranks].astype(np.float32)
    pairs, prob = deal_distribution(spec, hands)
    deal = np.zeros((n, n))
    deal[pairs[:, 0], pairs[:, 1]] = prob
    prior = deal.sum(1)
    # P(claim true | own hand) before any bidding, and whether the hand alone makes the claim.
    p_true_prior = np.einsum("cij,ij->ic", truth.astype(float), deal / prior[:, None])
    held = np.array([[truth[c, h][deal[h] > 0].all() for c in range(k)] for h in range(n)])
    blocks = family_blocks(b.rules.claims)
    family = np.zeros(k, dtype=int)
    for j, (_, lo, hi) in enumerate(blocks):
        family[lo:hi] = j
    names = [kind for kind, _, _ in blocks]

    roots = np.array(list(combinations(range(k), 2)), dtype=np.uint8)
    response_b = policy_rows(b, 0, counts, roots)
    j, _ = load_policy(str(A / "cfr69_opening_rollout_bench_20261020/j_policy"))  # June production policy
    opening = {"B": policy_rows(b, 0, counts, np.empty((1, 0), dtype=np.uint8))[0, :, 1:],
               "J": policy_rows(j, 0, counts, np.empty((1, 0), dtype=np.uint8))[0, :, 1:],
               "P22": np.load(A / "cfr69_meta_20261020/iteration_21/opening_policy.npy"),
               "M01": np.load(META / "solve/snapshot_01000/opening.npy"),
               "M02": np.load(META / "solve_m02/snapshot_01000/opening.npy")}
    response = {"B": response_b, "J": policy_rows(j, 0, counts, roots), "P22": response_b,
                "M01": np.load(META / "solve/snapshot_01000/response.npy"),
                "M02": np.load(META / "solve_m02/snapshot_01000/response.npy")}
    p2_first = policy_rows(b, 1, counts, np.arange(k, dtype=np.uint8)[:, None])
    out = {"opening": {}, "opening_tv": {}, "first_response_own_reach": {},
           "first_response_m02_reach": {}, "first_response_tv_m02_reach": {}}

    for name, rows in opening.items():
        w = prior[:, None] * rows
        out["opening"][name] = {
            "p_claim_true_given_own_hand": float((w * p_true_prior).sum()),
            "share_made_by_own_hand": float((w * held).sum()),
            "hand_information_bits": bits(prior, rows),
            "claims": {claim_short(b.rules, c): float(w[:, c].sum()) for c in range(12)},
        }
    labels = list(opening)
    for i, x in enumerate(labels):
        for y in labels[i + 1:]:
            fx = np.stack([opening[x][:, family == j].sum(1) for j in range(len(blocks))], 1)
            fy = np.stack([opening[y][:, family == j].sum(1) for j in range(len(blocks))], 1)
            out["opening_tv"][f"{x}-{y}"] = {"claim": tv(opening[x], opening[y], prior),
                                             "family": tv(fx, fy, prior)}

    def response_stats(policy, opener):
        acc = dict(reach=0., call=0., call_ev=0., raise_true=0., raise_held=0., jump=0., up=0., bits=0.)
        for i, (c, r) in enumerate(roots):
            w = deal * opening[opener][:, c][:, None] * p2_first[c, :, r + 1][None, :]
            wh = w.sum(1)
            if wh.sum() < 1e-12:
                continue
            post = w / np.clip(wh[:, None], 1e-300, None)  # P(h2 | h1, root) with B's reply
            row = response[policy][i]
            legal = np.arange(r + 1, k)
            raises = row[:, 1:][:, legal]
            acc["reach"] += wh.sum()
            acc["call"] += wh @ row[:, 0]
            acc["call_ev"] += wh @ (row[:, 0] * (1 - 2 * (truth[r] * post).sum(1)))
            acc["raise_true"] += wh @ (raises * np.einsum("aij,ij->ia", truth[legal].astype(float), post)).sum(1)
            acc["raise_held"] += wh @ (raises * held[:, legal]).sum(1)
            acc["jump"] += wh @ (raises * (legal - r)[None]).sum(1)
            acc["up"] += wh @ raises[:, family[legal] > family[r]].sum(1)
            acc["bits"] += wh.sum() * bits(wh, row)
        reach, raised = acc["reach"], acc["reach"] - acc["call"]
        return {"reach": reach, "call_rate": acc["call"] / reach,
                "call_ev_per_call_vs_b_reply": acc["call_ev"] / acc["call"],
                "raise_p_true": acc["raise_true"] / raised,
                "raise_made_by_own_hand": acc["raise_held"] / raised,
                "mean_raise_jump_claims": acc["jump"] / raised,
                "raise_to_higher_family": acc["up"] / raised,
                "hand_information_bits": acc["bits"] / reach}

    for name in ("B", "J", "P22", "M01", "M02"):
        out["first_response_own_reach"][name] = response_stats(name, name)
    for name in ("B", "J", "M01", "M02"):
        out["first_response_m02_reach"][name] = response_stats(name, "M02")
    for x, y in (("M01", "M02"), ("B", "M01"), ("B", "M02")):
        acc = dict(claim=0., family=0., call=0., reach=0.)
        for i, (c, r) in enumerate(roots):
            wh = (deal * opening["M02"][:, c][:, None] * p2_first[c, :, r + 1][None, :]).sum(1)
            if wh.sum() < 1e-12:
                continue
            p, q = response[x][i], response[y][i]
            fp = np.column_stack([p[:, 0]] + [p[:, 1:][:, family == j].sum(1) for j in range(len(blocks))])
            fq = np.column_stack([q[:, 0]] + [q[:, 1:][:, family == j].sum(1) for j in range(len(blocks))])
            acc["claim"] += tv(p, q, wh)
            acc["family"] += tv(fp, fq, wh)
            acc["call"] += float(wh @ np.abs(p[:, 0] - q[:, 0]))
            acc["reach"] += wh.sum()
        out["first_response_tv_m02_reach"][f"{x}-{y}"] = {
            "claim": acc["claim"] / acc["reach"], "family_and_call": acc["family"] / acc["reach"],
            "mean_abs_call_change": acc["call"] / acc["reach"]}
    out["families"] = names
    OUTPUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
