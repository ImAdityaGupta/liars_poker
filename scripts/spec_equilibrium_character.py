#!/usr/bin/env python3
"""How a near-equilibrium dense policy plays: game value, game length and bluffing.

For a saved DenseTabularPolicy, both seats play the policy. Reports:
- first_player_win: the policy's own self-play value for the first player;
- exploitability: exact (p_first + p_second - 1);
- claims per game: mean and distribution of the number of claims before the call;
- false_claim_rate: share of claims that are false for the actual two hands;
- bluff_rate: share of claims the claimant believes are more likely false than true, given
  its own hand and the opponent's actions so far (posterior from the policy itself);
- correct_call_rate: share of calls that win for the caller;
- first-claim spread: how many distinct opening claims carry at least 5% of play.
All quantities are exact expectations over deals and actions (no sampling).
"""
from __future__ import annotations

import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.modules.setdefault("fcntl", types.ModuleType("fcntl"))

import numpy as np

from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor, best_response_dense
from liars_poker.algo.resolve_dense import truth_tables
from liars_poker.serialization import load_policy


def character(path: str) -> dict:
    pol, _ = load_policy(path)
    pol.recompute_likelihoods()
    spec = pol.spec
    hands = pol.hands
    n = len(hands)
    prior = np.array([adjustment_factor(spec, (), h) for h in hands], dtype=float)
    joint = prior[:, None] * np.array([[adjustment_factor(spec, h, o) for o in hands] for h in hands], dtype=float)
    joint /= joint.sum()
    truth = truth_tables(pol).astype(float)  # [claim, h0, h1]
    S = pol.S.astype(np.float64)
    L0, L1 = pol.L_pid0.astype(np.float64), pol.L_pid1.astype(np.float64)
    H, _, A = S.shape
    k = A - 1
    popc = pol.popcount.astype(int)
    last = pol.last_claim.astype(int)

    reach_mass = np.zeros(H)
    call_mass = np.zeros(H)
    caller_wins = 0.0
    claim_mass = 0.0
    false_mass = 0.0
    bluff_mass = 0.0
    first_claims = np.zeros(k)
    for actor in (0, 1):
        hids = np.flatnonzero((popc & 1) == actor)
        own_l = (L0 if actor == 0 else L1)[hids]          # [m, n] actor's own reach by hand
        opp_l = (L1 if actor == 0 else L0)[hids]          # [m, n] opponent's reach by hand
        jt = joint if actor == 0 else joint.T            # [own, opp]
        opp_w = opp_l @ jt.T                              # [m, own]: sum_o joint[own,o] * opp_reach[o]
        reach_mass[hids] = (own_l * opp_w).sum(axis=1)
        s = S[hids]                                       # [m, own, A]
        # Calls: caller wins if the last claim is false.
        has_last = last[hids] >= 0
        call_w = own_l * s[:, :, 0]                       # [m, own]
        for c in range(k):
            sel = has_last & (last[hids] == c)
            if not sel.any():
                continue
            tc = truth[c] if actor == 0 else truth[c].T   # [own, opp]
            false_w = opp_l[sel] @ (jt * (1 - tc)).T      # [m_sel, own]
            caller_wins += float((call_w[sel] * false_w).sum())
        call_mass[hids] = (call_w * opp_w).sum(axis=1)
        # Claims: false for the actual hands, and believed false by the claimant.
        for c in range(k):
            tc = truth[c] if actor == 0 else truth[c].T
            w_claim = own_l * s[:, :, c + 1]              # [m, own]
            if not w_claim.any():
                continue
            true_w = opp_l @ (jt * tc).T                  # [m, own]
            mass = w_claim * opp_w
            claim_mass += float(mass.sum())
            false_mass += float((w_claim * (opp_w - true_w)).sum())
            p_true = np.where(opp_w > 0, true_w / np.where(opp_w > 0, opp_w, 1), 0.5)
            bluff_mass += float((mass * (p_true < 0.5)).sum())
            if actor == 0:
                first_claims[c] = float(mass[hids == 0].sum()) if (hids == 0).any() else 0.0
    lengths = np.bincount(popc, weights=call_mass, minlength=k + 1)
    total_calls = lengths.sum()
    dist = lengths / total_calls
    mean_len = float((np.arange(len(dist)) * dist).sum())
    cdf = np.cumsum(dist)
    _, log = best_response_dense(spec, pol, store_state_values=False)
    pf, ps = log["computer"].exploitability()
    # First-player self-play value.
    p1_wins = 0.0
    for actor in (0, 1):
        hids = np.flatnonzero((popc & 1) == actor)
        for c in range(k):
            sel = hids[last[hids] == c]
            if len(sel) == 0:
                continue
            tc = truth[c]
            # caller = actor; first player wins if (actor 0 calls and claim false) or (actor 1 calls and claim true)
            w = (L0[sel] * (S[sel, :, 0] if actor == 0 else 1)) if actor == 0 else L0[sel]
            v = (L1[sel] * S[sel, :, 0]) if actor == 1 else L1[sel]
            win = (1 - tc) if actor == 0 else tc
            p1_wins += float(np.einsum("mi,ij,mj->", w, joint * win, v))
    return {
        "spec": f"r{spec.ranks}_s{spec.suits}_h{spec.hand_size}", "claims": k, "hand_types": n,
        "exploitability": pf + ps - 1, "br_first": pf, "br_second": ps,
        "first_player_win_selfplay": p1_wins,
        "mean_claims_per_game": mean_len,
        "median_claims": int(np.searchsorted(cdf, 0.5)), "p90_claims": int(np.searchsorted(cdf, 0.9)),
        "max_claims_with_1pct": int(np.flatnonzero(dist >= 0.01).max()),
        "false_claim_rate": false_mass / claim_mass, "bluff_rate": bluff_mass / claim_mass,
        "correct_call_rate": caller_wins / total_calls,
        "opening_claims_over_5pct": int((first_claims / first_claims.sum() >= 0.05).sum()),
        "length_distribution": [round(float(x), 4) for x in dist],
    }


if __name__ == "__main__":
    for p in sys.argv[1:]:
        r = character(p)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
