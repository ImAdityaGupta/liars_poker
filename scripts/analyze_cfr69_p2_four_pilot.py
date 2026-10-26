"""Summarize timing, exact storage compression, and precision checks."""
from pathlib import Path
import json
import math
import sys
import time
import numpy as np
import zstandard as zstd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from liars_poker.serialization import load_policy
from liars_poker.algo.br_limited_batched import BatchedLimitedBestResponse


def main():
    root = ROOT / 'artifacts/cfr69_q_four_claim_pilot_20261024'
    reports = {}
    for file in sorted(root.glob('*/metrics.json')):
        j = json.loads(file.read_text())
        gpu = file.parent / 'gpu.csv'
        if gpu.exists():
            rows = [x.split(',') for x in gpu.read_text().splitlines() if len(x.split(',')) == 3]
            if rows:
                j['mean_gpu_utilization'] = float(np.mean([float(x[1]) for x in rows]))
                j['peak_gpu_memory_mib'] = max(float(x[2]) for x in rows)
        reports[file.parent.name] = j
    policy, _ = load_policy(str(ROOT / 'artifacts/cfr69_opening_rollout_bench_20261020/base_policy'))
    br = BatchedLimitedBestResponse(policy, depth=1)
    truth = np.stack(br.truth)
    pairs = np.load(ROOT / 'artifacts/cfr69_nested_meta_20261021/leaf_table_bj_16/hand_pairs.npy')
    storage = {}
    for name in ('b_gpu_2048', 'j_gpu_2048', 'b_shared_2048', 'j_shared_2048', 'long_8_128', 'shared_d1_4096'):
        path = root / name
        if not (path / 'values.npy').exists():
            continue
        values = np.load(path / 'values.npy', mmap_mode='r')
        panel = np.load(path / 'panel.npy')
        equal = 0
        compressed = 0
        compress_s = decompress_s = 0.
        compressor = zstd.ZstdCompressor(level=3)
        decompressor = zstd.ZstdDecompressor()
        for lo in range(0, len(values), 64):
            block = np.ascontiguousarray(values[lo:lo+64])
            actual = np.where(truth[panel[lo:lo+64, -1, None], pairs[:, 0], pairs[:, 1]], -1., 1.)
            equal += int((block == actual).sum())
            payload = block.tobytes()
            start = time.perf_counter()
            encoded = compressor.compress(payload)
            compress_s += time.perf_counter() - start
            start = time.perf_counter()
            decoded = decompressor.decompress(encoded)
            decompress_s += time.perf_counter() - start
            if decoded != payload:
                raise AssertionError('Lossless value compression failed')
            compressed += len(encoded)
        dense_bytes = math.comb(69, 4) * len(pairs) * 2
        storage[name] = {'exact_call_fraction': equal / values.size,
                         'zstd_fraction': compressed / values.nbytes,
                         'full_compressed_gib': dense_bytes * compressed / values.nbytes / 2**30,
                         'compression_mb_per_second': values.nbytes / compress_s / 1e6,
                         'decompression_mb_per_second': values.nbytes / decompress_s / 1e6}
        actions = path / 'first_actions.npy'
        if actions.exists():
            a = np.load(actions)
            if (a != -2).any():
                fraction = float((a >= 0).mean())
                storage[name]['raising_hand_fraction'] = fraction
                storage[name]['sparse_hand_rows_gib'] = (math.comb(69, 4) * 126 * fraction * 126 * 2 + math.comb(69, 4) * 24) / 2**30
    comparison = {}
    a = root / 'long_8_128/first_actions.npy'
    b = root / 'long_8_32_tf32/first_actions.npy'
    if a.exists() and b.exists():
        aa, bb = np.load(a), np.load(b)
        comparison['first_action_changed_fraction_tf32'] = float((aa != bb).mean())
        x = np.load(a.parent / 'values.npy', mmap_mode='r').astype(np.float32)
        y = np.load(b.parent / 'values.npy', mmap_mode='r').astype(np.float32)
        comparison['paired_table_rms_difference_tf32'] = float(np.sqrt(np.mean((x-y)**2)))
        comparison['note'] = 'Inference and resulting trajectory changes; not an isolated network RMSE.'
    output = {'reports': reports, 'storage': storage, 'numerics': comparison,
              'histories': math.comb(69, 4), 'hand_pairs': len(pairs),
              'dense_column_gib': math.comb(69, 4) * len(pairs) * 2 / 2**30,
              'menu_array_gib_per_option': math.comb(69, 4) * 126 * 4 / 2**30}
    (root / 'overview.json').write_text(json.dumps(output, indent=2))
    print(json.dumps({k: v for k, v in output.items() if k != 'reports'}, indent=2))


if __name__ == '__main__':
    main()
