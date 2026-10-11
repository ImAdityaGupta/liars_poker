"""Exact value of each starting hand when a policy plays itself (18-claim scale).

A history is a set of claims (claims only go up), so it is a bitmask over the k
claims; 2^k histories in all. One forward pass, layer by layer in the number of
claims made, computes each player's reach per (history, hand). Every call then
ends the game with a known outcome once both hands are fixed, giving the exact
matrix V[h1, h2] = P(opener wins). Hand values are blocker-weighted averages of V.

A backward pass gives each hand's exact best-response value against the policy,
per seat. Their deal-weighted totals reproduce the policy's p_first / p_second,
which checks the whole computation.

Usage:
    python scripts/hand_values_exact.py POLICY_DIR [POLICY_DIR ...] [--out FILE.json]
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

CHUNK = 1 << 16
MASK_CHUNK = 4096  # histories per network query; keeps peak memory to tens of MB


class Game:
    def __init__(self, spec):
        self.spec = spec
        rules = rules_for_spec(spec)
        self.claims = rules.claims
        self.k = k = len(rules.claims)
        self.hands = possible_starting_hands(spec)
        n = len(self.hands)
        self.counts = np.zeros((n, spec.ranks), dtype=np.float32)
        for i, hand in enumerate(self.hands):
            for card in hand:
                self.counts[i, card_rank(card, spec) - 1] += 1
        # W[i, j]: number of deals giving the opener hand i and the responder hand j (symmetric).
        self.W = np.array([[adjustment_factor(spec, (), a) * adjustment_factor(spec, a, b) for b in self.hands]
                           for a in self.hands])
        # T[c, i, j]: claim c is true for the combined hands (claimant P1, caller P2 -> P1 wins iff true).
        self.T = np.array([[[float(resolve_call_winner(spec, (c, CALL), a, b) == 'P1') for b in self.hands]
                            for a in self.hands] for c in range(k)])
        # legal[top + 1, col]: legal action columns after top claim `top` (row 0: opening). Column 0 is CALL.
        self.legal = np.zeros((k + 1, k + 1), dtype=bool)
        for top in [None, *range(k)]:
            for action in rules.legal_actions_from_last(top):
                self.legal[0 if top is None else top + 1, 0 if action == CALL else action + 1] = True
        masks = np.arange(1 << k, dtype=np.int64)
        self.popcount = np.array([int(m).bit_count() for m in masks], dtype=np.int16)
        self.top = np.where(masks > 0, np.floor(np.log2(np.maximum(masks, 1))).astype(np.int64), -1)
        self.layers = [np.flatnonzero(self.popcount == L) for L in range(k + 1)]

    def label(self, i):
        return ''.join(str(int(card_rank(card, self.spec))) for card in self.hands[i])


@torch.no_grad()
def action_probs(policy, game, pid, masks):
    """(len(masks), n_hands, k + 1) legal-masked action probabilities for player pid."""
    n, k = len(game.hands), game.k
    bits = ((masks[:, None] >> np.arange(k)) & 1).astype(np.float32)
    feats = np.concatenate((np.repeat(game.counts[None], len(masks), 0),
                            np.repeat(bits[:, None, :], n, 1)), axis=2).reshape(-1, game.spec.ranks + k)
    feats = policy.encoder.extend_numpy(feats)
    logits = np.concatenate([policy._model(pid)(torch.from_numpy(feats[s:s + CHUNK])).numpy()
                             for s in range(0, len(feats), CHUNK)]).astype(np.float64).reshape(len(masks), n, k + 1)
    legal = game.legal[game.top[masks] + 1][:, None, :]
    logits = np.where(legal, logits, -np.inf)
    probs = np.exp(logits - logits.max(axis=2, keepdims=True))
    return probs / probs.sum(axis=2, keepdims=True)


def forward(policy, game):
    """Reach of each player per (history, own hand), and the mover's call probability."""
    H, n, k = 1 << game.k, len(game.hands), game.k
    reach = np.zeros((2, H, n))
    reach[:, 0] = 1.0
    pcall = np.zeros((H, n))
    for L, layer in enumerate(game.layers):
        mover = L % 2
        for start in range(0, len(layer), MASK_CHUNK):
            masks = layer[start:start + MASK_CHUNK]
            probs = action_probs(policy, game, mover, masks)
            pcall[masks] = probs[:, :, 0]
            for c in range(k):
                ok = (game.top[masks] < c) & game.legal[game.top[masks] + 1, c + 1]
                parents = masks[ok]
                children = parents | (1 << c)
                reach[mover, children] = reach[mover, parents] * probs[ok, :, c + 1]
                reach[1 - mover, children] = reach[1 - mover, parents]
    return reach, pcall


def self_play_matrix(game, reach, pcall):
    """V[i, j] = P(opener with hand i beats responder with hand j) under self-play."""
    n = len(game.hands)
    V = np.zeros((n, n))
    for L in range(1, game.k + 1):
        caller = L % 2
        for t in range(game.k):
            hs = game.layers[L][game.top[game.layers[L]] == t]
            if hs.size == 0:
                continue
            r0, r1, pc = reach[0, hs], reach[1, hs], pcall[hs]
            M = (r0 * pc).T @ r1 if caller == 0 else r0.T @ (r1 * pc)  # M[i, j]: prob of a call at top t
            # The claimant is the non-caller; P1 wins iff (P1 claimed) == (claim true).
            V += M * (game.T[t] if caller == 1 else 1 - game.T[t])
    return V


def best_response(game, reach, pcall, b):
    """Exact best-response win probability per own hand for seat b against the policy in the other seat."""
    o = 1 - b
    H, n = 1 << game.k, len(game.hands)
    U = np.zeros((H, n))  # sum over opponent hands of deal weight x opponent reach x BR win prob
    win_if_true = game.W[None] * game.T  # [t, h, h_o]: b's weighted win when the claim is true
    win_if_false = game.W[None] * (1 - game.T)
    for L in range(game.k, -1, -1):
        masks = game.layers[L]
        top = game.top[masks]
        cont = np.full((len(masks), n), -np.inf) if L % 2 == b else np.zeros((len(masks), n))
        for c in range(game.k):
            ok = (top < c) & game.legal[top + 1, c + 1]
            child = U[masks[ok] | (1 << c)]
            if L % 2 == b:
                cont[ok] = np.maximum(cont[ok], child)
            else:
                cont[ok] += child
        call = np.zeros((len(masks), n))
        if L > 0:
            r_o = reach[o, masks]
            for t in np.unique(top):
                sel = top == t
                if L % 2 == b:  # b calls: b wins iff the opponent's claim is false
                    call[sel] = r_o[sel] @ win_if_false[t].T
                else:  # opponent calls b's claim: b wins iff it is true
                    call[sel] = (r_o[sel] * pcall[masks[sel]]) @ win_if_true[t].T
        if L % 2 == b:
            U[masks] = np.maximum(cont, call) if L > 0 else cont
        else:
            U[masks] = cont + call
    return U[0]


def analyse(path, game=None):
    policy, spec = load_policy(path)
    policy.eval()
    game = game or Game(spec)
    t0 = time.time()
    reach, pcall = forward(policy, game)
    V = self_play_matrix(game, reach, pcall)
    W = game.W
    br = [best_response(game, reach, pcall, b) for b in (0, 1)]
    deal = W.sum(1) / W.sum()
    open_value = (W * V).sum(1) / W.sum(1)
    resp_value = (W * (1 - V)).sum(0) / W.sum(0)
    br_open, br_resp = br[0] / W.sum(1), br[1] / W.sum(0)
    p_first, p_second = br[0].sum() / W.sum(), br[1].sum() / W.sum()
    hands = []
    for i in range(len(game.hands)):
        hands.append({
            'hand': game.label(i), 'deal_prob': deal[i],
            'opener_win': open_value[i], 'opener_ev': 2 * open_value[i] - 1, 'opener_br_win': br_open[i],
            'responder_win': resp_value[i], 'responder_ev': 2 * resp_value[i] - 1, 'responder_br_win': br_resp[i],
        })
    return game, {
        'policy': str(path),
        'self_play_opener_win': float((W * V).sum() / W.sum()),
        'p_first': p_first, 'p_second': p_second, 'exploitability': p_first + p_second - 1,
        'hands': hands,
        'V_opener_win': V.tolist(), 'hand_labels': [game.label(i) for i in range(len(game.hands))],
        'seconds': round(time.time() - t0, 1),
    }


def print_table(res):
    print(f"\n{res['policy']}")
    print(f"self-play opener win {res['self_play_opener_win']:.6f}   exact BR: p_first {res['p_first']:.6f} "
          f"p_second {res['p_second']:.6f} exploitability {res['exploitability']:.6f}   ({res['seconds']} s)")
    for seat in ('opener', 'responder'):
        print(f"  {seat}: hand  deal%   win     EV      BR win  gap")
        for h in sorted(res['hands'], key=lambda h: -h[f'{seat}_win']):
            print(f"         {h['hand']:>4}  {100 * h['deal_prob']:5.2f}  {h[f'{seat}_win']:.4f} {h[f'{seat}_ev']:+.4f}  "
                  f"{h[f'{seat}_br_win']:.4f}  {h[f'{seat}_br_win'] - h[f'{seat}_win']:.5f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('policies', nargs='+')
    parser.add_argument('--out')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    game, results = None, []
    for path in args.policies:
        game, res = analyse(path, game)
        print_table(res)
        results.append(res)
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1, default=float))


if __name__ == '__main__':
    main()
