"""Compare equivalent first-only R1 leaf-value paths on the 5090."""
from __future__ import annotations

import argparse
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
from scripts.benchmark_cfr69_first_response_leaves import run_prefix
from scripts import run_cfr69_guarded_first_response as runner


def uniforms_for(c: int, r: int, a: int, rep: int, rows: int, k: int) -> np.ndarray:
    rng = np.random.default_rng(np.random.SeedSequence([20261020, c, r, a, rep + 10000]))
    return rng.random((rows, k), dtype=np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-root', type=Path,
                    default=Path('artifacts/cfr69_guarded_first_response_clean_cheap_20261021'))
    ap.add_argument('--root', default='10,11')
    ap.add_argument('--mode', choices=('baseline', 'precomputed', 'rep_batched',
                                       'action_batched'), required=True)
    ap.add_argument('--max-actions', type=int, default=0)
    ap.add_argument('--action-group', type=int, default=4)
    ap.add_argument('--json-out', type=Path)
    args = ap.parse_args()

    torch.set_num_threads(1)
    c, r = map(int, args.root.split(','))
    opening = np.load(runner.P22_PATH).astype(np.float32)
    policy, spec = load_policy(str(runner.B_PATH))
    policy.device = torch.device('cuda')
    policy.model_p1.to(policy.device)
    policy.model_p2.to(policy.device)
    policy.eval()
    panel_doc = json.loads(runner.PANEL_PATH.read_text())
    panel = [(int(x['c']), int(x['r'])) for x in panel_doc['panels']['100']['roots']]
    actions_by_root = {root: runner.action_list(root[1], opening.shape[1]) for root in panel}
    response_rows = runner.saved_response_rows(args.run_root, panel, actions_by_root, 1)
    br = runner.OverlayResponder(policy, opening, response_rows, cache_size=300_000)
    engine = BatchedOpeningRollout(str(runner.B_PATH), 'cuda',
                                   responder_opening_policy=opening)
    engine.responder = br
    engine.batch_responder = True
    engine.responder_history_batch_size = runner.HISTORY_BATCH
    pairs, _ = deal_distribution(spec, br.hands)
    pairs = pairs[opening[pairs[:, 0], c] > 0]
    h0 = pairs[:, 0].astype(np.uint8)
    h1 = pairs[:, 1].astype(np.uint8)
    rows = len(h0)
    actions = runner.action_list(r, br.k)[1:]
    if args.max_actions:
        actions = actions[:args.max_actions]
    reps = runner.VALUE_REPS
    k = br.k

    started = time.perf_counter()
    first_table = None
    if args.mode != 'baseline':
        table = np.full((k, br.n), -2, dtype=np.int64)
        hands = np.arange(br.n)
        for a in actions:
            hid = (1 << c) | (1 << r) | (1 << a)
            table[a] = br.depth_one_choices_many([hid] * br.n, hands, 1,
                                                  history_batch_size=runner.HISTORY_BATCH)
        first_table = torch.as_tensor(table, device='cuda')
    precompute_seconds = time.perf_counter() - started
    torch.cuda.synchronize()
    rollout_started = time.perf_counter()
    results = np.empty((len(actions), rows), dtype=np.float32)

    if args.mode in ('baseline', 'precomputed'):
        for ai, a in enumerate(actions):
            acc = np.zeros(rows, dtype=np.float64)
            for rep in range(reps):
                uniforms = uniforms_for(c, r, a, rep, rows, k)
                for lo in range(0, rows, runner.BATCH):
                    hi = min(rows, lo + runner.BATCH)
                    acc[lo:hi] += run_prefix(
                        engine, h0[lo:hi], h1[lo:hi], c, r,
                        np.full(hi-lo, a, dtype=np.uint8), uniforms[lo:hi],
                        responder_first_only=True,
                        first_choices_by_claim=first_table)
            results[ai] = (acc / reps).astype(np.float32)
    elif args.mode == 'rep_batched':
        h0_rep = np.tile(h0, reps)
        h1_rep = np.tile(h1, reps)
        for ai, a in enumerate(actions):
            uniforms = np.concatenate(
                [uniforms_for(c, r, a, rep, rows, k) for rep in range(reps)])
            a_rep = np.full(len(h0_rep), a, dtype=np.uint8)
            out = np.empty(len(h0_rep), dtype=np.float32)
            for lo in range(0, len(out), runner.BATCH):
                hi = min(len(out), lo + runner.BATCH)
                out[lo:hi] = run_prefix(engine, h0_rep[lo:hi], h1_rep[lo:hi],
                                        c, r, a_rep[lo:hi], uniforms[lo:hi],
                                        responder_first_only=True,
                                        first_choices_by_claim=first_table)
            results[ai] = out.reshape(reps, rows).mean(axis=0)
    else:
        h0_rep = np.tile(h0, reps)
        h1_rep = np.tile(h1, reps)
        for first in range(0, len(actions), args.action_group):
            group = actions[first:first+args.action_group]
            h0_all = np.tile(h0_rep, len(group))
            h1_all = np.tile(h1_rep, len(group))
            a_all = np.concatenate([np.full(len(h0_rep), a, dtype=np.uint8)
                                    for a in group])
            uniforms = np.concatenate([
                uniforms_for(c, r, a, rep, rows, k)
                for a in group for rep in range(reps)])
            out = np.empty(len(h0_all), dtype=np.float32)
            for lo in range(0, len(out), runner.BATCH):
                hi = min(len(out), lo + runner.BATCH)
                out[lo:hi] = run_prefix(engine, h0_all[lo:hi], h1_all[lo:hi],
                                        c, r, a_all[lo:hi], uniforms[lo:hi],
                                        responder_first_only=True,
                                        first_choices_by_claim=first_table)
            results[first:first+len(group)] = out.reshape(len(group), reps, rows).mean(axis=1)

    torch.cuda.synchronize()
    rollout_seconds = time.perf_counter() - rollout_started
    saved_path = args.run_root / 'roots' / f'c{c:02d}_r{r:02d}' / 'column_R1_first_only.npy'
    saved = np.load(saved_path)[1:1+len(actions)][:, h0, h1] if saved_path.exists() else None
    delta = np.abs(results.astype(np.float64) - saved.astype(np.float64)) if saved is not None else None
    report = {
        'mode': args.mode, 'root': [c, r], 'actions': len(actions), 'pairs': rows,
        'replicates': reps, 'action_group': args.action_group,
        'precompute_seconds': round(precompute_seconds, 3),
        'rollout_seconds': round(rollout_seconds, 3),
        'total_seconds': round(precompute_seconds + rollout_seconds, 3),
        'responder_choices_cached': len(engine.later_choices),
        'network_rows': int(br.network_rows),
        'saved_column_exists': saved is not None,
        'max_abs_error_vs_saved': float(delta.max()) if delta is not None else None,
        'mean_abs_error_vs_saved': float(delta.mean()) if delta is not None else None,
    }
    print(json.dumps(report), flush=True)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
