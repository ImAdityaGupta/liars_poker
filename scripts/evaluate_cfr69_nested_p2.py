"""Whole-game P2 crossplay for B, J, and exported nested P2 averages.

The exported menu commits to B/J/R_i/Call at P2's second decision. R_i then
replans at every later P2 decision against its original frozen P1 snapshot.
"""
from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from liars_poker.serialization import load_policy
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution
from scripts.benchmark_cfr69_batched_p2_depth3 import triple_index
from scripts.cfr69_nested_responder_source import responder_snapshot
from scripts.evaluate_cfr69_nested_first import load_snapshot
from scripts.run_cfr69_guarded_first_response import OverlayResponder
from scripts.run_cfr69_nested_table_first import fallback_policy_rows
from scripts.run_cfr69_start_depth3_pilot import rollout_three_claim_prefix


def sample(probs: np.ndarray, draw: np.ndarray) -> np.ndarray:
    return (np.cumsum(probs, axis=-1) <= draw[:, None]).sum(axis=-1).clip(
        0, probs.shape[-1]-1)


@torch.inference_mode()
def p1_response_probs(engine: BatchedOpeningRollout, h0: np.ndarray,
                      c: np.ndarray, r: np.ndarray) -> np.ndarray:
    device = engine.device
    history = torch.zeros((len(h0), engine.n_claims), device=device)
    idx = torch.arange(len(h0), device=device)
    history[idx, torch.as_tensor(c.astype(np.int64), device=device)] = 1
    history[idx, torch.as_tensor(r.astype(np.int64), device=device)] = 1
    hands = torch.as_tensor(h0.astype(np.int64), device=device)
    last = torch.as_tensor(r.astype(np.int64), device=device)
    x = torch.cat((engine.hand_features[hands], history), dim=1)
    logits = engine.model[0](x)
    logits[:, 1:].masked_fill_(engine.claim_indices[None, :] <= last[:, None], -torch.inf)
    return torch.softmax(logits, 1).cpu().numpy()


@torch.inference_mode()
def responder_suffix(engine: BatchedOpeningRollout, h0: np.ndarray, h1: np.ndarray,
                     claims: np.ndarray, uniforms: np.ndarray) -> np.ndarray:
    """Generalized run_prefix for mixed public triples in one batch."""
    device = engine.device
    h0t = torch.as_tensor(h0.astype(np.int64), device=device)
    h1t = torch.as_tensor(h1.astype(np.int64), device=device)
    triple = torch.as_tensor(claims.astype(np.int64), device=device)
    last = triple[:, 2]
    draw = torch.as_tensor(uniforms, dtype=torch.float32, device=device)
    active = torch.arange(len(h0), device=device)
    history = torch.zeros((len(h0), engine.n_claims), device=device)
    history.scatter_(1, triple, 1)
    mass = torch.ones(len(h0), device=device)
    result = torch.zeros(len(h0), device=device)
    for depth in range(3, engine.n_claims):
        if not len(active):
            break
        actor = depth & 1
        hand = h1t if actor else h0t
        if actor:
            choices = engine._response_actions(history, last, hand, depth-1)
            call = (choices == -1).float()
        else:
            x = torch.cat((engine.hand_features[hand], history), dim=1)
            logits = engine.model[0](x)
            legal = engine.claim_indices[None, :] > last[:, None]
            logits[:, 1:].masked_fill_(~legal, -torch.inf)
            probs = torch.softmax(logits, 1)
            call = probs[:, 0]
        sign = torch.where(engine.truth[last, h0t, h1t], 1.0, -1.0)
        if not actor:
            sign = -sign
        result[active] += mass * call * sign
        mass *= 1-call
        keep = (mass >= 1e-12) & (last < engine.n_claims-1)
        if not bool(keep.any()):
            break
        if actor:
            next_claim = choices[keep]
        else:
            raised = probs[keep, 1:]
            threshold = draw[active[keep], depth] * raised.sum(1)
            next_claim = (torch.cumsum(raised, 1) <= threshold[:, None]).sum(1).clamp_max(engine.n_claims-1)
        active = active[keep]
        h0t, h1t = h0t[keep], h1t[keep]
        history = history[keep]
        history.scatter_(1, next_claim[:, None], 1)
        last, mass = next_claim, mass[keep]
    return result.cpu().numpy()


def one_combo(p1_name: str, p2_name: str, h0: np.ndarray, h1: np.ndarray,
              uniforms: np.ndarray, opening: dict, first: dict,
              p1_engines: dict, suffix: dict, response: np.ndarray,
              menu: np.ndarray, options: list[str], pair_index: np.ndarray,
              public3: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, dict]:
    k = truth.shape[0]
    n = len(h0)
    payoff = np.empty(n, np.float32)
    c = sample(opening[p1_name][h0], uniforms[:, 0]).astype(np.int64)
    p2_probs = first[p2_name][c, h1]
    r_action = sample(p2_probs, uniforms[:, 1])
    called = r_action == 0
    payoff[called] = np.where(truth[c[called], h0[called], h1[called]], 1, -1)
    alive = np.flatnonzero(~called)
    if not len(alive):
        return payoff, {'p2_first_call': int(called.sum()), 'p1_call': 0, 'menu': {}}
    r = r_action[alive]-1
    cc, hh0, hh1 = c[alive], h0[alive], h1[alive]
    if np.any(r <= cc):
        raise AssertionError('P2 sampled an illegal first claim')
    if p1_name == 'M03':
        p1_probs = response[pair_index[cc, r], hh0]
    else:
        p1_probs = p1_response_probs(p1_engines[p1_name], hh0, cc, r)
    a_action = sample(p1_probs, uniforms[alive, 2])
    p1_called = a_action == 0
    ids = alive[p1_called]
    payoff[ids] = np.where(truth[r[p1_called], h0[ids], h1[ids]], -1, 1)
    continuing = np.flatnonzero(~p1_called)
    active = alive[continuing]
    if not len(active):
        return payoff, {'p2_first_call': int(called.sum()),
                        'p1_call': int(p1_called.sum()), 'menu': {}}
    a = a_action[continuing]-1
    cr, rr = cc[continuing], r[continuing]
    if np.any(a <= rr):
        raise AssertionError('P1 sampled an illegal response claim')
    triples = np.column_stack((cr, rr, a)).astype(np.uint8)
    if p2_name == 'M03':
        positions = public3[cr, rr, a]
        menu_probs = menu[positions, h1[active]]
        menu_choice = sample(menu_probs, uniforms[active, 3])
        assigned = np.asarray(options)[menu_choice]
    else:
        assigned = np.full(len(active), p2_name, dtype='<U8')
    counts = {}
    for option in options:
        take = np.flatnonzero(assigned == option)
        if not len(take):
            continue
        counts[option] = int(len(take))
        ids = active[take]
        if option == 'Call':
            payoff[ids] = np.where(truth[a[take], h0[ids], h1[ids]], 1, -1)
        elif option.startswith('R'):
            payoff[ids] = responder_suffix(suffix[option], h0[ids], h1[ids],
                                           triples[take], uniforms[ids])
        else:
            payoff[ids] = rollout_three_claim_prefix(suffix[option], h0[ids], h1[ids],
                                                      triples[take], uniforms[ids])
    return payoff, {'p2_first_call': int(called.sum()),
                    'p1_call': int(p1_called.sum()), 'menu': counts}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--blueprint', type=Path, required=True)
    ap.add_argument('--j-policy', type=Path, required=True)
    ap.add_argument('--p1-snapshot', type=Path, required=True)
    ap.add_argument('--p2-export', type=Path, required=True)
    ap.add_argument('--run-root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--games', type=int, default=32768)
    ap.add_argument('--batch', type=int, default=1024)
    ap.add_argument('--seed', type=int, default=20261025)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    began = time.perf_counter()
    b_policy, spec = load_policy(str(args.blueprint))
    j_policy, j_spec = load_policy(str(args.j_policy))
    if j_spec != spec:
        raise ValueError('B/J game mismatch')
    j_policy.device = torch.device('cuda')
    j_policy.model_p1.to('cuda')
    j_policy.model_p2.to('cuda')
    j_policy.eval()
    b = BatchedOpeningRollout(str(args.blueprint), 'cuda')
    j = BatchedOpeningRollout(str(args.blueprint), 'cuda', opponent=str(args.j_policy))
    # The J P1 control uses J's P1 network at every P1 decision.
    j_p1 = BatchedOpeningRollout(str(args.j_policy), 'cuda')
    p1_engines = {'B': b, 'J': j_p1}
    n, k = len(b.hands), b.n_claims
    m03_opening, m03_rows = load_snapshot(args.p1_snapshot, n, k)
    m03_response = np.load(args.p1_snapshot/'response.npy', mmap_mode='r')
    pair_index = np.full((k, k), -1, np.int32)
    for index, (c, r) in enumerate(combinations(range(k), 2)):
        pair_index[c, r] = index
    opening = {'B': fallback_policy_rows(b, 0, np.empty((1, 0), np.uint8))[0, :, 1:].cpu().numpy(),
               'J': fallback_policy_rows(j_p1, 0, np.empty((1, 0), np.uint8))[0, :, 1:].cpu().numpy(),
               'M03': m03_opening}
    first = {'B': fallback_policy_rows(b, 1, np.arange(k, dtype=np.uint8)[:, None]).cpu().numpy(),
             'J': fallback_policy_rows(j, 1, np.arange(k, dtype=np.uint8)[:, None]).cpu().numpy(),
             'M03': np.load(args.p2_export/'p2_first.npy', mmap_mode='r')}
    menu = np.load(args.p2_export/'p2_menu.npy', mmap_mode='r')
    manifest = json.loads((args.p2_export/'manifest.json').read_text(encoding='utf-8'))
    options = manifest['options']
    public3 = triple_index(k).cpu().numpy()
    truth = b.truth.cpu().numpy()
    pairs, weights = deal_distribution(spec, b.hands)
    rng = np.random.default_rng(args.seed)
    suffix = {'B': b, 'J': j}
    for option in options:
        if not option.startswith('R'):
            continue
        number = int(option[1:])
        snapshot = responder_snapshot(args.run_root, number)
        original, _ = load_policy(str(args.blueprint))
        original.device = torch.device('cuda')
        original.model_p1.to('cuda'); original.model_p2.to('cuda'); original.eval()
        source_opening, source_rows = load_snapshot(snapshot, n, k)
        responder = OverlayResponder(original, source_opening, source_rows,
                                     cache_size=50000)
        engine = BatchedOpeningRollout(str(args.blueprint), 'cuda')
        engine.responder = responder
        engine.batch_responder = True
        engine.responder_history_batch_size = 32
        suffix[option] = engine
    names = ('B', 'J', 'M03')
    results = {}
    for p1_name in names:
        streams = {p2_name: [] for p2_name in names}
        counts = {p2_name: {'p2_first_call': 0, 'p1_call': 0, 'menu': {}}
                  for p2_name in names}
        p1_model = j_p1.model[0] if p1_name == 'J' else b.model[0]
        for engine in suffix.values():
            engine.model = (p1_model, engine.model[1])
        for at in range(0, args.games, args.batch):
            count = min(args.batch, args.games-at)
            sampled = pairs[rng.choice(len(pairs), size=count, p=weights)]
            h0, h1 = sampled[:, 0].astype(np.uint8), sampled[:, 1].astype(np.uint8)
            uniforms = rng.random((count, k), dtype=np.float32)
            for p2_name in names:
                values, detail = one_combo(p1_name, p2_name, h0, h1, uniforms,
                                           opening, first, p1_engines, suffix,
                                           m03_response, menu, options,
                                           pair_index, public3, truth)
                streams[p2_name].append(values)
                counts[p2_name]['p2_first_call'] += detail['p2_first_call']
                counts[p2_name]['p1_call'] += detail['p1_call']
                for option, used in detail['menu'].items():
                    counts[p2_name]['menu'][option] = counts[p2_name]['menu'].get(option, 0)+used
            if at % (args.batch*8) == 0:
                print(json.dumps({'p1': p1_name, 'games': at+count,
                                  'total': args.games, 'seconds': time.perf_counter()-began}), flush=True)
        results[p1_name] = {}
        for p2_name in names:
            values = np.concatenate(streams[p2_name])
            win = (1+float(values.mean()))/2
            se = float(values.std(ddof=1))/(2*np.sqrt(len(values)))
            results[p1_name][p2_name] = {'p1_win': win,
                                         'p1_win_ci95': [win-1.96*se, win+1.96*se],
                                         'counts': counts[p2_name]}
        for baseline in ('B', 'J'):
            diff = (np.concatenate(streams['M03']) - np.concatenate(streams[baseline]))/2
            gain = float(diff.mean()); se = float(diff.std(ddof=1))/np.sqrt(len(diff))
            results[p1_name]['M03'][f'paired_p1_gain_vs_p2_{baseline}'] = {
                'difference': gain, 'ci95': [gain-1.96*se, gain+1.96*se]}
        (args.output/'metrics.json').write_text(json.dumps({'games': args.games,
            'seed': args.seed, 'p2_export': str(args.p2_export), 'scores': results,
            'elapsed_seconds': time.perf_counter()-began}, indent=2), encoding='utf-8')
    print(json.dumps({'complete': True, 'scores': results,
                      'seconds': time.perf_counter()-began}), flush=True)


if __name__ == '__main__':
    main()
