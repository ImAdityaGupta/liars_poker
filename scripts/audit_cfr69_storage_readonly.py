"""Read-only remote storage inventory; samples compression without writing archives."""
import collections
import json
import os
from pathlib import Path
import shutil
import zlib

ROOT = Path('/root/liars_poker/artifacts')
groups = collections.defaultdict(lambda: {'bytes': 0, 'files': 0})
seen = set()
large = []
for directory, _, files in os.walk(ROOT):
    for name in files:
        path = Path(directory) / name
        if path.is_symlink():
            continue
        stat = path.stat()
        key = (stat.st_dev, stat.st_ino)
        if key in seen:
            continue
        seen.add(key)
        relative = path.relative_to(ROOT)
        run = relative.parts[0]
        if 'leaf_table' in str(relative):
            kind = 'leaf_tables'
        elif any(p.startswith('column_') for p in relative.parts):
            kind = 'continuation_columns'
        elif 'checkpoint' in name:
            kind = 'checkpoints'
        elif any(p.startswith('snapshot_') for p in relative.parts):
            kind = 'snapshots'
        else:
            kind = 'other'
        group = groups[(run, kind)]
        group['bytes'] += stat.st_blocks * 512
        group['files'] += 1
        if stat.st_size > 300 * 1024**2:
            large.append((path, stat))

result = {'disk': dict(zip(('total', 'used', 'free'), shutil.disk_usage(ROOT))),
          'groups': [{'run': k[0], 'kind': k[1], **v}
                     for k, v in sorted(groups.items(), key=lambda kv: -kv[1]['bytes'])
                     if v['bytes'] > 200 * 1024**2], 'compression_samples': []}
try:
    import zstandard
    compressor = zstandard.ZstdCompressor(level=3).compress
    algorithm = 'zstd-3'
except ImportError:
    compressor = lambda data: zlib.compress(data, 1)
    algorithm = 'zlib-1'

representatives = []
for fragment in ('leaf_table_bj_16/values.npy', 'leaf_table_r9_full_16/values.npy',
                 'solve_m10/checkpoint.pt', 'solve_q09/checkpoint.pt',
                 'cfr69_r_meta_20261024/rolling_checkpoint.pt',
                 'solve_r01/snapshot_00500/p2_second_packed.npy',
                 'solve_r06/snapshot_02000/p2_second_packed.npy',
                 'solve_rho02/snapshot_02000/p2_second_packed.npy',
                 'leaf_table_p1_base_16/j_vs_b.npy',
                 'leaf_table_p1_base_16/call_vs_b.npy'):
    representatives.extend((p, s) for p, s in large if fragment in str(p))
for path, stat in representatives:
    raw = packed = 0
    block = 256 * 1024
    with path.open('rb') as handle:
        for i in range(16):
            handle.seek((stat.st_size - block) * i // 15)
            data = handle.read(block)
            raw += len(data)
            packed += len(compressor(data))
    result['compression_samples'].append({
        'path': str(path.relative_to(ROOT)), 'file_bytes': stat.st_size,
        'algorithm': algorithm, 'sampled_bytes': raw,
        'sample_compressed_fraction': packed / raw,
        'estimated_saving_bytes': int(stat.st_size * (1 - packed / raw)),
        'note': 'Uniform independent block sample; estimate only, originals untouched.'})
print(json.dumps(result, indent=2))
