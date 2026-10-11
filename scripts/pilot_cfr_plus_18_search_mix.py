#!/usr/bin/env python3
"""Audit unsafe search probabilities and local blueprint blends on 18 claims."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from liars_poker.algo.br_exact_dense_to_dense import best_response_dense
from liars_poker.policies.neural import compile_neural_to_dense
from liars_poker.policies.tabular_dense import DenseTabularPolicy
from liars_poker.serialization import load_policy


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--search', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--audit-only', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(2)
    base, spec = load_policy(str(args.base))
    if not isinstance(base, DenseTabularPolicy):
        base = compile_neural_to_dense(base, batch_size=65536)
    search, other_spec = load_policy(str(args.search))
    if spec != other_spec:
        raise ValueError('Spec mismatch')
    valid = search.legal_mask[:, None, :]
    mass = search.S.sum(axis=2)
    tv = np.abs(search.S - base.S).sum(axis=2) / 2
    audit = {'max_probability_sum_error': float(np.max(np.abs(mass - 1))),
             'max_illegal_probability': float(np.max(np.abs(search.S * ~valid))),
             'mean_total_variation_all_rows': float(tv.mean()),
             'max_total_variation_any_row': float(tv.max()),
             'fraction_rows_tv_above_0.1': float(np.mean(tv > 0.1)),
             'root_tv_mean': float(tv[0].mean()),
             'root_tv_max': float(tv[0].max())}
    if audit['max_probability_sum_error'] > 1e-5 or audit['max_illegal_probability'] > 1e-6:
        raise AssertionError(audit)
    if args.audit_only:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({'audit': audit}, indent=2), encoding='utf-8')
        print(json.dumps(audit), flush=True)
        return
    mix = DenseTabularPolicy(spec)
    rows = []
    for weight in (0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0):
        mix.S[:] = (1 - weight) * base.S + weight * search.S
        mix.recompute_likelihoods()
        _, meta = best_response_dense(spec, mix, store_state_values=False)
        seats = meta['computer'].exploitability()
        row = {'search_weight': weight, 'p_first': seats[0],
               'p_second': seats[1], 'exploitability': sum(seats) - 1}
        rows.append(row)
        print(json.dumps(row), flush=True)
        del meta
    result = {'audit': audit, 'mix': rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stage = args.output.with_suffix('.tmp')
    stage.write_text(json.dumps(result, indent=2), encoding='utf-8')
    stage.replace(args.output)


if __name__ == '__main__':
    main()
