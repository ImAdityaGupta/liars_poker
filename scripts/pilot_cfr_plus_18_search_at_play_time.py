#!/usr/bin/env python3
"""Measure depth-two re-solving on saved 18-claim blueprint B2."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from liars_poker.algo.br_exact_dense_to_dense import adjustment_factor
from liars_poker.algo.br_exact_dense_to_dense import best_response_dense
from liars_poker.algo.br_limited_dense import LimitedBestResponse
from liars_poker.algo.resolve_dense import (
    blueprint_continuation, build_unsafe_depth_two, truth_tables,
    unsafe_depth_two_batch, sbr_alternatives, sbr_depth_two_batch,
)
from liars_poker.eval.match_dense import evaluate_dense_match
from liars_poker.policies.neural import compile_neural_to_dense
from liars_poker.policies.tabular_dense import DenseTabularPolicy
from liars_poker.serialization import load_policy
from liars_poker.serialization import save_policy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--iterations', type=int, nargs='+', default=[100, 500, 2000])
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--full-search', action='store_true')
    parser.add_argument('--gadget', choices=['unsafe', 'sbr'], default='unsafe')
    parser.add_argument('--root-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    started = time.perf_counter()
    source, spec = load_policy(str(args.policy))
    if not isinstance(source, DenseTabularPolicy):
        if torch.cuda.is_available():
            source.model_p1.to('cuda')
            source.model_p2.to('cuda')
            source.device = torch.device('cuda')
        dense = compile_neural_to_dense(source, batch_size=65536)
    else:
        dense = source
    compile_s = time.perf_counter() - started
    truth = truth_tables(dense)
    reference_truth = np.asarray(LimitedBestResponse(dense, depth=1).truth)
    if not np.array_equal(truth, reference_truth):
        raise AssertionError('Claim truth tables disagree with existing BR')
    start = time.perf_counter()
    continuation = blueprint_continuation(dense, truth)
    continuation_s = time.perf_counter() - start
    blockers = np.asarray([[adjustment_factor(spec, a, b) for b in dense.hands]
                           for a in dense.hands], dtype=np.float64)
    own_prior = np.asarray([adjustment_factor(spec, (), hand)
                            for hand in dense.hands], dtype=np.float64)
    joint = own_prior[:, None] * blockers
    p0 = float((joint * continuation[0]).sum() / joint.sum())
    direct_p0 = evaluate_dense_match(spec, dense, dense)['P1']
    if abs(p0 - direct_p0) > 2e-5:
        raise AssertionError(f'Blueprint continuation mismatch: {p0} vs {direct_p0}')
    alternatives = None
    alt_check = None
    if args.gadget == 'sbr':
        br_policy, _ = best_response_dense(spec, dense, store_state_values=False)
        alternatives = sbr_alternatives(dense, br_policy, truth)
        expected_opponent_wins = float((joint.sum(axis=0) * alternatives[0][0]).sum() / joint.sum())
        direct_opponent_wins = evaluate_dense_match(spec, dense, br_policy)['P2']
        alt_check = {'root_opponent_br_wins': expected_opponent_wins,
                     'direct_opponent_br_wins': direct_opponent_wins}
        if abs(expected_opponent_wins - direct_opponent_wins) > 2e-5:
            raise AssertionError(f'BR alternative mismatch: {alt_check}')
    if args.full_search:
        if len(args.iterations) != 1:
            parser.error('--full-search requires one --iterations value')
        search, timing = build_unsafe_depth_two(
            dense, continuation, truth, iterations=args.iterations[0],
            batch_size=args.batch, device='cuda' if torch.cuda.is_available() else 'cpu',
            alternatives=alternatives)
        print(f'build: {timing}', flush=True)
        _, old_meta = best_response_dense(spec, dense, store_state_values=False)
        old_seats = old_meta['computer'].exploitability()
        del old_meta
        _, new_meta = best_response_dense(spec, search, store_state_values=False)
        new_seats = new_meta['computer'].exploitability()
        del new_meta
        versus = (evaluate_dense_match(spec, search, dense)['P1'],
                  evaluate_dense_match(spec, dense, search)['P2'])
        save_policy(search, str(args.output.parent / 'search_policy'))
        result = {'policy': str(args.policy), 'spec': spec.to_json(),
                  'gadget': args.gadget, 'alternative_check': alt_check,
                  'compile_s': compile_s, 'continuation_s': continuation_s,
                  'blueprint_match_p0': p0, 'direct_match_p0': direct_p0,
                  'build': timing, 'base_br_seats': old_seats,
                  'search_br_seats': new_seats,
                  'base_exploitability': sum(old_seats) - 1,
                  'search_exploitability': sum(new_seats) - 1,
                  'search_vs_blueprint_seats': versus,
                  'search_vs_blueprint_advantage': sum(versus) - 1}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        staged = args.output.with_suffix('.tmp')
        staged.write_text(json.dumps(result, indent=2), encoding='utf-8')
        staged.replace(args.output)
        print(f'results: {args.output}', flush=True)
        return
    # The first two claim-depths have the largest branching factor. A few
    # later groups reveal how much faster the shrinking subgames become.
    groups = []
    for last in (-1, 3, 7, 11, 15):
        if args.root_only and last != -1:
            continue
        for seat in (0, 1):
            if last == -1:
                if seat == 1:
                    continue
                states = [0]
            else:
                states = [h for h in range(1 << last, 1 << (last + 1))
                          if (h.bit_count() & 1) == seat]
                if not states:
                    continue
                states = states[:args.batch]
            groups.append((last, seat, states))
    measurements = []
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    solver = unsafe_depth_two_batch if alternatives is None else sbr_depth_two_batch
    for last, seat, states in groups:
        for iterations in args.iterations:
            start = time.perf_counter()
            extra = {} if alternatives is None else {'alternatives': alternatives[seat][states]}
            result = solver(dense, continuation, truth, states,
                            iterations=iterations, device=device, **extra)
            if device == 'cuda':
                torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            measurement = {'last_claim': last, 'seat': seat, 'states': len(states),
                           'iterations': iterations, 'elapsed_s': seconds,
                           'seconds_per_state': seconds / len(states),
                           'leaves': result['leaves'],
                           'nash_gap_mean': float(result['subgame_nash_gap'].mean()),
                           'nash_gap_max': float(result['subgame_nash_gap'].max()),
                           'range_mass_min': float(result['range_mass'].min())}
            measurements.append(measurement)
            print(json.dumps(measurement), flush=True)
    output = {'policy': str(args.policy), 'spec': spec.to_json(), 'device': device,
              'gadget': args.gadget, 'alternative_check': alt_check,
              'compile_s': compile_s, 'continuation_s': continuation_s,
              'blueprint_p0': p0, 'direct_match_p0': direct_p0,
              'truth_parity': True, 'measurements': measurements}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    staged = args.output.with_suffix('.tmp')
    staged.write_text(json.dumps(output, indent=2), encoding='utf-8')
    staged.replace(args.output)
    print(f'results: {args.output}', flush=True)


if __name__ == '__main__':
    main()
