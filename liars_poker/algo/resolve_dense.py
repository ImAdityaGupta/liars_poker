"""Small public-state re-solving primitives for dense two-player policies.

The SBR pilot below uses exact blueprint best-response opt-out values. Its
depth limit and nested re-solves do not establish a safety guarantee.
"""
from __future__ import annotations

import numpy as np
import torch

from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor
from liars_poker.core import card_rank
from liars_poker.infoset import CALL
from liars_poker.policies.tabular_dense import DenseTabularPolicy


def truth_tables(policy: DenseTabularPolicy) -> np.ndarray:
    """truth[claim, player-zero hand, player-one hand]."""
    spec = policy.spec
    if spec.allow_exact:
        raise NotImplementedError("Exact is not yet supported by dense re-solving")
    counts = np.asarray([[sum(card_rank(c, spec) == rank for c in hand)
                          for rank in range(1, spec.ranks + 1)]
                         for hand in policy.hands], dtype=np.int16)
    result = []
    for kind, value in policy.rules.claims:
        if kind == 'TwoPair':
            a, b = policy.rules.two_pair_ranks[value]
            true = ((counts[:, a - 1, None] + counts[None, :, a - 1] >= 2)
                    & (counts[:, b - 1, None] + counts[None, :, b - 1] >= 2))
        elif kind == 'FullHouse':
            a, b = policy.rules.full_house_ranks[value]
            true = ((counts[:, a - 1, None] + counts[None, :, a - 1] >= 3)
                    & (counts[:, b - 1, None] + counts[None, :, b - 1] >= 2))
        else:
            threshold = {'RankHigh': 1, 'Pair': 2, 'Trips': 3, 'Quads': 4}[kind]
            true = counts[:, value - 1, None] + counts[None, :, value - 1] >= threshold
        result.append(true)
    return np.asarray(result, dtype=bool)


def blueprint_continuation(policy: DenseTabularPolicy,
                           truth: np.ndarray | None = None) -> np.ndarray:
    """P(player zero wins | both play policy from hid, exact hand pair).

    The array is indexed [public history bitmask, P0 hand, P1 hand]. Calls use
    the last claim's truth table. Strictly increasing claims make reverse hid
    order a valid backward pass.
    """
    if policy.spec.allow_exact:
        raise NotImplementedError("Exact is not yet supported by dense re-solving")
    if truth is None:
        truth = truth_tables(policy)
    h_count, n, _ = policy.S.shape
    value = np.empty((h_count, n, n), dtype=np.float32)
    for hid in range(h_count - 1, -1, -1):
        actor = hid.bit_count() & 1
        row = policy.S[hid]
        if hid:
            terminal = (~truth[hid.bit_length() - 1] if actor == 0
                        else truth[hid.bit_length() - 1]).astype(np.float32)
            current = ((row[:, 0, None] if actor == 0 else row[None, :, 0])
                       * terminal)
        else:
            current = np.zeros((n, n), dtype=np.float32)
        start = hid.bit_length()
        for claim in range(start, policy.k):
            child = hid | (1 << claim)
            prob = row[:, claim + 1, None] if actor == 0 else row[None, :, claim + 1]
            current += prob * value[child]
        value[hid] = current
    return value


def _regret_match(regret: torch.Tensor, valid: torch.Tensor,
                  dim: int) -> torch.Tensor:
    positive = regret.clamp_min(0) * valid
    total = positive.sum(dim=dim, keepdim=True)
    uniform = valid / valid.sum(dim=dim, keepdim=True).clamp_min(1)
    return torch.where(total > 0, positive / total.clamp_min(1e-30), uniform)


def _depth_two_inputs(policy: DenseTabularPolicy, continuation: np.ndarray,
                      truth: np.ndarray, histories: list[int],
                      own_reach: np.ndarray | None) -> tuple:
    if policy.spec.allow_exact:
        raise NotImplementedError("Exact is not yet supported by dense re-solving")
    if not histories:
        raise ValueError('Need histories')
    last = histories[0].bit_length() - 1
    seat = histories[0].bit_count() & 1
    if any(h.bit_length() - 1 != last or h.bit_count() & 1 != seat for h in histories):
        raise ValueError('Histories must share last claim and acting seat')
    n = len(policy.hands)
    root_actions = policy.legal_actions[histories[0]]
    m = len(root_actions)
    replies = [((CALL,) if action == CALL else
                policy.legal_actions[histories[0] | (1 << action)])
               for action in root_actions]
    width = max(map(len, replies))
    payoff = np.zeros((len(histories), m, width, n, n), dtype=np.float32)
    valid = np.zeros((m, width), dtype=np.float32)
    for r, action in enumerate(root_actions):
        valid[r, :len(replies[r])] = 1
        for j, reply in enumerate(replies[r]):
            for b, hid in enumerate(histories):
                if action == CALL:
                    p0 = (~truth[hid.bit_length() - 1]).astype(np.float32) if seat == 0 else truth[hid.bit_length() - 1].astype(np.float32)
                else:
                    child = hid | (1 << action)
                    if reply == CALL:
                        p0 = truth[action].astype(np.float32) if seat == 0 else (~truth[action]).astype(np.float32)
                    else:
                        p0 = continuation[child | (1 << reply)]
                payoff[b, r, j] = 2 * (p0 if seat == 0 else 1 - p0.T) - 1
    blockers = np.asarray([[adjustment_factor(policy.spec, a, b)
                            for b in policy.hands] for a in policy.hands], dtype=np.float32)
    own_prior = np.asarray([adjustment_factor(policy.spec, (), hand)
                            for hand in policy.hands], dtype=np.float32)
    chance = np.empty((len(histories), n, n), dtype=np.float32)
    range_mass = np.empty(len(histories), dtype=np.float32)
    for b, hid in enumerate(histories):
        own = (policy.L_pid0 if seat == 0 else policy.L_pid1)[hid] if own_reach is None else own_reach[b]
        opp = (policy.L_pid1 if seat == 0 else policy.L_pid0)[hid]
        weight = blockers * own_prior[:, None] * own[:, None] * opp[None, :]
        mass = weight.sum()
        range_mass[b] = mass
        chance[b] = weight / mass if mass > 0 else np.zeros_like(weight)
    return payoff, chance, valid, range_mass, root_actions


def unsafe_depth_two_batch(policy: DenseTabularPolicy, continuation: np.ndarray,
                           truth: np.ndarray, histories: list[int], *,
                           iterations: int = 500, device: str = 'cuda',
                           own_reach: np.ndarray | None = None) -> dict:
    """Solve D=2 from histories with the same last claim and actor."""
    if iterations < 1:
        raise ValueError('Need positive iterations')
    payoff, chance, valid, range_mass, root_actions = _depth_two_inputs(
        policy, continuation, truth, histories, own_reach)
    n = len(policy.hands)
    m, width = valid.shape
    dev = torch.device(device)
    u = torch.as_tensor(payoff, device=dev)
    w = torch.as_tensor(chance, device=dev)
    legal = torch.as_tensor(valid, device=dev)[None, :, :, None]
    r0 = torch.zeros((len(histories), m, n), device=dev)
    r1 = torch.zeros((len(histories), m, width, n), device=dev)
    xsum = torch.zeros_like(r0)
    ysum = torch.zeros_like(r1)
    x = torch.full_like(r0, 1 / m)
    y = _regret_match(r1, legal, dim=2)
    for t in range(1, iterations + 1):
        continuation_payoff = torch.einsum('brjik,brjk->brik', u, y)
        root_values = torch.einsum('bik,brik->bri', w, continuation_payoff)
        baseline = (x * root_values).sum(dim=1, keepdim=True)
        r0 = (r0 + root_values - baseline).clamp_min_(0)
        x = _regret_match(r0, torch.ones_like(r0), dim=1)
        opponent_values = -torch.einsum('bik,bri,brjik->brjk', w, x, u)
        opponent_baseline = (y * opponent_values).sum(dim=2, keepdim=True)
        r1 = (r1 + (opponent_values - opponent_baseline) * legal).clamp_min_(0)
        y = _regret_match(r1, legal, dim=2)
        xsum += t * x
        ysum += t * y
    denominator = iterations * (iterations + 1) / 2
    average = xsum / denominator
    opponent_average = ysum / denominator
    first_cf = torch.einsum('bik,brjk,brjik->bri', w, opponent_average, u)
    second_cf = torch.einsum('bik,bri,brjik->brjk', w, average, u)
    first_best = first_cf.max(dim=1).values.sum(dim=1)
    second_best = second_cf.masked_fill(legal == 0, float('inf')).min(dim=2).values.sum(dim=(1, 2))
    gap = first_best - second_best
    return {'root_strategy': average.cpu().numpy(),
            'root_actions': root_actions, 'subgame_nash_gap': gap.cpu().numpy(),
            'range_mass': range_mass, 'leaves': int(valid.sum())}


def sbr_alternatives(policy: DenseTabularPolicy, br_policy: DenseTabularPolicy,
                     truth: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Conditional opponent BR wins against the blueprint at every public state.

    Each seat's opponent uses the global exact BR against the searcher's
    blueprint strategy. The conditional hand distribution includes the
    blueprint searcher's own reach and card removal, but excludes the BR
    opponent's own reach, as counterfactual values require.
    """
    if truth is None:
        truth = truth_tables(policy)
    n = len(policy.hands)
    prior = np.asarray([adjustment_factor(policy.spec, (), h)
                        for h in policy.hands], dtype=np.float64)
    blockers = np.asarray([[adjustment_factor(policy.spec, a, b)
                            for b in policy.hands] for a in policy.hands], dtype=np.float64)
    output = []
    for seat in (0, 1):
        mixed = DenseTabularPolicy(policy.spec)
        mixed.S[:] = policy.S
        actor = policy.popcount & 1
        mixed.S[actor != seat] = br_policy.S[actor != seat]
        p0 = blueprint_continuation(mixed, truth)
        own = policy.L_pid0 if seat == 0 else policy.L_pid1
        weight = own.astype(np.float64)[:, :, None] * prior[None, :, None] * blockers[None, :, :]
        opponent_wins = (1 - p0) if seat == 0 else p0.transpose(0, 2, 1)
        denominator = weight.sum(axis=1)
        values = np.divide((weight * opponent_wins).sum(axis=1), denominator,
                           out=np.zeros_like(denominator), where=denominator > 0)
        output.append(values.astype(np.float32))
    return output[0], output[1]


def sbr_depth_two_batch(policy: DenseTabularPolicy, continuation: np.ndarray,
                        truth: np.ndarray, histories: list[int], alternatives: np.ndarray,
                        *, iterations: int = 500, device: str = 'cuda',
                        own_reach: np.ndarray | None = None) -> dict:
    """Depth-two game with opponent-hand opt-out values (searcher wins units)."""
    if iterations < 1:
        raise ValueError('Need positive iterations')
    payoff, chance, valid, range_mass, root_actions = _depth_two_inputs(
        policy, continuation, truth, histories, own_reach)
    n = len(policy.hands)
    m, width = valid.shape
    if alternatives.shape != (len(histories), n):
        raise ValueError('Alternatives must have shape [histories, opponent hands]')
    dev = torch.device(device)
    u = torch.as_tensor(payoff, device=dev)
    w = torch.as_tensor(chance, device=dev)
    optout = torch.as_tensor(1 - 2 * alternatives, device=dev)
    legal = torch.as_tensor(valid, device=dev)[None, :, :, None]
    r0 = torch.zeros((len(histories), m, n), device=dev)
    r1 = torch.zeros((len(histories), m, width, n), device=dev)
    rg = torch.zeros((len(histories), 2, n), device=dev)
    xsum, ysum, gsum = torch.zeros_like(r0), torch.zeros_like(r1), torch.zeros_like(rg)
    x = torch.full_like(r0, 1 / m)
    y = _regret_match(r1, legal, dim=2)
    g = torch.full_like(rg, 0.5)
    for t in range(1, iterations + 1):
        enter = g[:, 1, :]
        weighted_enter = w * enter[:, None, :]
        root_values = torch.einsum('bik,brjik,brjk->bri', weighted_enter, u, y)
        baseline = (x * root_values).sum(dim=1, keepdim=True)
        r0 = (r0 + root_values - baseline).clamp_min_(0)
        x = _regret_match(r0, torch.ones_like(r0), dim=1)
        # The enter/opt-out choice belongs to this same player: exclude its
        # own reach from counterfactual regret at the reply infoset.
        opp_values = -torch.einsum('bik,bri,brjik->brjk', w, x, u)
        opp_baseline = (y * opp_values).sum(dim=2, keepdim=True)
        r1 = (r1 + (opp_values - opp_baseline) * legal).clamp_min_(0)
        y = _regret_match(r1, legal, dim=2)
        enter_value = -torch.einsum('bik,bri,brjk,brjik->bk', w, x, y, u)
        optout_value = -w.sum(dim=1) * optout
        gadget_values = torch.stack((optout_value, enter_value), dim=1)
        gadget_baseline = (g * gadget_values).sum(dim=1, keepdim=True)
        rg = (rg + gadget_values - gadget_baseline).clamp_min_(0)
        g = _regret_match(rg, torch.ones_like(rg), dim=1)
        xsum += t * x
        ysum += t * y * g[:, 1, None, None, :]
        gsum += t * g
    denominator = iterations * (iterations + 1) / 2
    average = xsum / denominator
    gadget_average = gsum / denominator
    opponent_average = ysum / gsum[:, 1, None, None, :].clamp_min(1e-30)
    entry = gadget_average[:, 1, :]
    weighted = w * entry[:, None, :]
    first_cf = torch.einsum('bik,brjk,brjik->bri', weighted, opponent_average, u)
    optout_constant = (w.sum(dim=1) * gadget_average[:, 0, :] * optout).sum(dim=1)
    first_best = first_cf.max(dim=1).values.sum(dim=1) + optout_constant
    fixed_enter = torch.einsum('bik,bri,brjik->brjk', w, average, u)
    best_reply = fixed_enter.masked_fill(legal == 0, float('inf')).min(dim=2).values.sum(dim=1)
    best_gadget = torch.minimum(best_reply, w.sum(dim=1) * optout).sum(dim=1)
    gap = first_best - best_gadget
    return {'root_strategy': average.cpu().numpy(),
            'root_actions': root_actions, 'subgame_nash_gap': gap.cpu().numpy(),
            'entry_probability': entry.cpu().numpy(),
            'range_mass': range_mass, 'leaves': int(valid.sum())}


def build_unsafe_depth_two(policy: DenseTabularPolicy, continuation: np.ndarray,
                           truth: np.ndarray, *, iterations: int = 500,
                           batch_size: int = 512, device: str = 'cuda',
                           alternatives: tuple[np.ndarray, np.ndarray] | None = None
                           ) -> tuple[DenseTabularPolicy, dict]:
    """Tabulate both seats' nested depth-two re-solves against a blueprint."""
    import time
    start = time.perf_counter()
    result = DenseTabularPolicy(policy.spec)
    result.S[:] = policy.S
    h_count, n, _ = result.S.shape
    by_seat = []
    for seat in (0, 1):
        own_reach = np.zeros((h_count, n), dtype=np.float32)
        own_reach[0] = 1
        solved = 0
        skipped = 0
        gap_sum = 0.0
        if seat == 0:
            solver = unsafe_depth_two_batch if alternatives is None else sbr_depth_two_batch
            extra = {} if alternatives is None else {'alternatives': alternatives[seat][:1]}
            root = solver(policy, continuation, truth, [0],
                          iterations=iterations, device=device,
                          own_reach=own_reach[:1], **extra)
            result.S[0] = 0
            for r, action in enumerate(root['root_actions']):
                result.S[0, :, action + 1] = root['root_strategy'][0, r]
            solved += 1
            gap_sum += float(root['subgame_nash_gap'][0])
        for claim in range(policy.k):
            lo, hi = 1 << claim, 1 << (claim + 1)
            ids = np.arange(lo, hi, dtype=np.int64)
            parent = ids ^ lo
            maker_is_searcher = (policy.popcount[parent] & 1) == seat
            own_reach[lo:hi] = own_reach[parent]
            if np.any(maker_is_searcher):
                own_reach[ids[maker_is_searcher]] *= result.S[parent[maker_is_searcher], :, claim + 1]
            actor = (policy.popcount[lo:hi] & 1) == seat
            candidate = ids[actor]
            active = candidate[np.any(own_reach[candidate] > 0, axis=1)]
            skipped += len(candidate) - len(active)
            for at in range(0, len(active), batch_size):
                block = active[at:at + batch_size]
                solver = unsafe_depth_two_batch if alternatives is None else sbr_depth_two_batch
                extra = {} if alternatives is None else {'alternatives': alternatives[seat][block]}
                batch = solver(policy, continuation, truth,
                               block.tolist(), iterations=iterations,
                               device=device, own_reach=own_reach[block], **extra)
                cols = [0 if a == CALL else a + 1 for a in batch['root_actions']]
                result.S[block] = 0
                for r, col in enumerate(cols):
                    result.S[block, :, col] = batch['root_strategy'][:, r, :]
                solved += len(block)
                gap_sum += float(np.sum(batch['subgame_nash_gap']))
        by_seat.append({'seat': seat, 'solved_states': solved,
                        'skipped_zero_own_reach': skipped,
                        'mean_subgame_nash_gap': gap_sum / max(solved, 1)})
    result.recompute_likelihoods()
    return result, {'elapsed_s': time.perf_counter() - start,
                    'iterations': iterations, 'batch_size': batch_size,
                    'seats': by_seat}
