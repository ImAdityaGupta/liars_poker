"""Measure full-size CPU leaf access and exact expected frontier query counts.

This is a data-access/branch-count pilot, not a four-ply CFR solver. Its
projections exclude regret updates, menu sampling, and checkpoint export.
"""
import os
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import argparse
import ctypes
from itertools import combinations
import json
import math
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.benchmark_cfr69_opening_rollouts import BatchedOpeningRollout, deal_distribution
from liars_poker.serialization import load_policy
from scripts.run_cfr69_nested_table_first import write_json


@torch.inference_mode()
def frontier(args):
    engine = BatchedOpeningRollout(args.blueprint, 'cuda')
    _, spec = load_policy(args.blueprint)
    pairs, weights = deal_distribution(spec, engine.hands)
    hand_weight = np.bincount(pairs[:, 0], weights=weights, minlength=126)
    first = np.load(Path(args.snapshot) / 'p2_first.npy')
    triples = np.asarray(list(combinations(range(69), 3)), dtype=np.uint8)
    per_hand = np.zeros(126, np.float64)
    no_call = np.zeros(126, np.float64)
    started = time.perf_counter()
    for lo in range(0, len(triples), 256):
        roots = triples[lo:lo+256].astype(np.int64)
        h = torch.zeros((len(roots), 69), device='cuda')
        h.scatter_(1, torch.as_tensor(roots, device='cuda'), 1)
        features = torch.cat((engine.hand_features[None].expand(len(roots), -1, -1),
                              h[:, None].expand(-1, 126, -1)), dim=2)
        logits = engine.model[1](features.reshape(-1, 75)).reshape(-1, 126, 70)
        legal = engine.claim_indices[None, :] > torch.as_tensor(roots[:, -1], device='cuda')[:, None]
        logits[:, :, 1:].masked_fill_(~legal[:, None], -torch.inf)
        call = torch.softmax(logits, dim=2)[:, :, 0].cpu().numpy()
        first_raise = first[roots[:, 0], :, roots[:, 1] + 1]
        per_hand += (first_raise * (1-call)).sum(axis=0)
        no_call += first_raise.sum(axis=0)
    baseline_seconds = time.perf_counter() - started
    attacker = np.load(args.attacker)
    choices = attacker['response']
    opening = attacker['opening']
    p2count = np.zeros(126)
    for hand in range(126):
        c = int(opening[hand])
        for r in range(c+1, 69):
            a = int(choices[c, r, hand])
            if a >= 0:
                p2count[hand] += 68-a
    return {'p1_leaf_queries_per_deal_b_second': float(hand_weight @ per_hand),
            'p1_leaf_queries_per_deal_no_second_call': float(hand_weight @ no_call),
            'p2_leaf_queries_per_deal_frozen_early_attacker': float(hand_weight @ p2count),
            'baseline_second_call_inference_seconds': baseline_seconds}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', required=True)
    ap.add_argument('--blueprint', default='artifacts/cfr69_opening_rollout_bench_20261020/base_policy')
    ap.add_argument('--snapshot', default='artifacts/cfr69_p2_nested_meta_20261023/solve_q09/snapshot_02000')
    ap.add_argument('--attacker', default='artifacts/cfr69_p2_nested_meta_20261023/evaluation_q08/optimized_early_d1/restricted_policy_0.npz')
    args = ap.parse_args()
    torch.set_num_threads(8)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    counts = frontier(args)
    write_json(out / 'frontier.json', counts)
    print(json.dumps(counts), flush=True)
    entries = math.comb(69, 4) * 14160
    started = time.perf_counter()
    source = torch.empty((entries, 2), dtype=torch.float16, pin_memory=True)
    source.fill_(0.125)
    allocation = time.perf_counter() - started
    fn = ctypes.CDLL(str(ROOT / 'artifacts/cfr69_four_gather.so')).cfr69_gather_baselines
    fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int]
    fn.restype = None
    rng = np.random.default_rng(20261024)
    reports = []
    for batch in (100000, 500000, 2000000):
        cpu_indices = torch.empty(batch, dtype=torch.int64, pin_memory=True)
        cpu_indices.numpy()[:] = rng.integers(0, entries, size=batch, dtype=np.int64)
        gpu_indices = cpu_indices.cuda()
        destination = torch.empty((batch, 2), dtype=torch.float16, pin_memory=True)
        gpu_output = torch.empty((batch, 2), dtype=torch.float16, device='cuda')
        for threads in (1, 4, 8, 20, 32):
            times = []
            for rep in range(4):
                gpu_indices = torch.randint(entries, (batch,), device='cuda', dtype=torch.int64)
                torch.cuda.synchronize()
                start = time.perf_counter()
                cpu_indices.copy_(gpu_indices)
                fn(source.data_ptr(), cpu_indices.data_ptr(), destination.data_ptr(), batch, threads)
                gpu_output.copy_(destination, non_blocking=True)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - start)
            if not bool((gpu_output == .125).all()):
                raise AssertionError('Leaf gather failed')
            reports.append({'batch': batch, 'threads': threads,
                            'median_seconds': float(np.median(times[1:])),
                            'million_rows_per_second': batch / np.median(times[1:]) / 1e6})
            print(json.dumps(reports[-1]), flush=True)
    write_json(out / 'metrics.json', {'frontier': counts, 'baseline_host_bytes': source.nbytes,
                                     'allocation_seconds': allocation, 'access': reports})


if __name__ == '__main__':
    main()
