"""Head-to-head match between two saved neural policies, with a 95% CI.

Deals are stratified: every (P1 hand, P2 hand) pair is played with its exact
combinatorial weight. Calls are averaged along each trajectory: at every node
where CALL is legal, the trajectory banks p(CALL) x (call outcome) exactly and
continues with a claim sampled from the renormalised non-call actions. This is
unbiased, and the only remaining noise comes from which claims are sampled.

Usage:
    python scripts/play_policies_head_to_head.py POLICY_A POLICY_B [--reps 200]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor  # noqa: E402
from liars_poker.core import card_rank, possible_starting_hands  # noqa: E402
from liars_poker.env import resolve_call_winner, rules_for_spec  # noqa: E402
from liars_poker.infoset import CALL  # noqa: E402
from liars_poker.serialization import load_policy  # noqa: E402


def game_tables(spec):
    rules = rules_for_spec(spec)
    k = len(rules.claims)
    hands = possible_starting_hands(spec)
    counts = np.zeros((len(hands), spec.ranks), dtype=np.float32)
    for i, hand in enumerate(hands):
        for card in hand:
            counts[i, card_rank(card, spec) - 1] += 1
    weights = np.array([[adjustment_factor(spec, (), a) * adjustment_factor(spec, a, b) for b in hands]
                        for a in hands])
    pairs = np.argwhere(weights > 0)
    pair_w = weights[pairs[:, 0], pairs[:, 1]]
    pair_w = pair_w / pair_w.sum()
    # true[p, c]: claim c holds for hand pair p (claimant P1, caller P2 -> P1 wins iff true).
    true = np.array([[resolve_call_winner(spec, (c, CALL), hands[a], hands[b]) == 'P1' for c in range(k)]
                     for a, b in pairs])
    # legal[c + 1, col]: legal action columns after last claim c (row 0: opening). Column 0 is CALL.
    legal = np.zeros((k + 1, k + 1), dtype=bool)
    for last in [None, *range(k)]:
        for action in rules.legal_actions_from_last(last):
            legal[0 if last is None else last + 1, 0 if action == CALL else action + 1] = True
    return k, counts, pairs, pair_w, true, legal


@torch.no_grad()
def p1_win_prob(first, second, tables, reps, seed, chunk=1 << 15):
    """Per-replicate weighted P(first-seated policy wins). Returns array of shape (reps,)."""
    k, counts, pairs, pair_w, true, legal = tables
    rng = np.random.default_rng(seed)
    n_pairs = len(pairs)
    out = np.zeros(reps)
    policies = (first, second)
    for start in range(0, reps * n_pairs, chunk):
        idx = np.arange(start, min(start + chunk, reps * n_pairs))
        pair = idx % n_pairs
        rep = idx // n_pairs
        n = len(idx)
        hand = (counts[pairs[pair, 0]], counts[pairs[pair, 1]])
        hist = np.zeros((n, k), dtype=np.float32)
        last = np.full(n, -1)
        alive = np.ones(n)  # probability no call has happened yet
        value = np.zeros(n)  # banked P(P1 wins)
        for step in range(k + 1):
            pid = step % 2
            live = np.flatnonzero(alive > 0)
            if live.size == 0:
                break
            mask = legal[last[live] + 1]
            feats = torch.from_numpy(np.concatenate((hand[pid][live], hist[live]), axis=1))
            logits = policies[pid]._model(pid)(feats).numpy().astype(np.float64)
            logits[~mask] = -np.inf
            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            if step > 0:
                # Caller is pid; claimant is the other player. P1 wins iff (claimant P1) == (claim true).
                claim_true = true[pair[live], last[live]]
                p1_wins = claim_true if pid == 1 else ~claim_true
                value[live] += alive[live] * probs[:, 0] * p1_wins
                alive[live] *= 1 - probs[:, 0]
            raise_probs = probs[:, 1:]
            total = raise_probs.sum(axis=1)
            stop = total <= 0
            alive[live[stop]] = 0
            go = np.flatnonzero(~stop)
            cum = np.cumsum(raise_probs[go] / total[go, None], axis=1)
            draws = rng.random(n)
            pick = (cum < draws[live[go], None]).sum(axis=1).clip(max=k - 1)
            rows = live[go]
            hist[rows, pick] = 1
            last[rows] = pick
        np.add.at(out, rep, value * pair_w[pair])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('policy_a')
    parser.add_argument('policy_b')
    parser.add_argument('--reps', type=int, default=200, help='trajectories per hand pair and seating')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    a, spec_a = load_policy(args.policy_a)
    b, spec_b = load_policy(args.policy_b)
    assert spec_a == spec_b, 'policies are for different specs'
    for p in (a, b):
        assert not p.encoder.claim_probability_features, 'claim-probability features not supported'
        p.eval()
    tables = game_tables(spec_a)
    t0 = time.time()
    a_first = p1_win_prob(a, b, tables, args.reps, args.seed)
    b_first = p1_win_prob(b, a, tables, args.reps, args.seed + 1)
    a_second = 1 - b_first
    score = 0.5 * (a_first + a_second)

    def ci(x):
        m = x.mean()
        h = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
        return {'mean': m, 'ci95': [m - h, m + h]}

    result = {
        'policy_a': args.policy_a, 'policy_b': args.policy_b,
        'reps_per_pair_and_seat': args.reps, 'hand_pairs': len(tables[2]),
        'trajectories': 2 * args.reps * len(tables[2]),
        'a_win_rate_both_seats': ci(score),
        'a_win_rate_as_first': ci(a_first),
        'a_win_rate_as_second': ci(a_second),
        'seconds': round(time.time() - t0, 1),
    }
    print(json.dumps(result, indent=1, default=float))


if __name__ == '__main__':
    main()
