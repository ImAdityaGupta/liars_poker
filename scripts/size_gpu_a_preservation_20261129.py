"""Measure a proposed lossless backup without writing an archive or deleting files."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time
import zstandard as zstd

root = Path('/root/liars_poker')
chosen = {}
for game, update in [('5v3', 31000), ('3v5', 30500), ('3v5', 31000)]:
    folder = root/f'artifacts/showdown_rank6_hybrid34_20261029/{game}-hybrid/snapshots/{update:08d}i'
    for path in folder.rglob('*'):
        if path.is_file():
            chosen[path] = f'{game}@{update}'

for run, names in {
    'pbs_strong_A_20261112': [f'model_slot{i:02d}.pt' for i in range(1, 22)],
    'pbs_depth_A_20261111': ['model_slot01.pt', 'model_slot11.pt', 'model_slot58.pt'],
    'pbs55_seat_A_20261110': ['round0005.pt', 'round0009.pt', 'round0013.pt'],
    'pbs55_representation_learning_20261110': ['round0021.pt'],
}.items():
    for name in names:
        path = root/'artifacts'/run/name
        assert path.is_file(), path
        chosen[path] = 'selected_research_models'

for path in (root/'artifacts').rglob('*'):
    if path.is_file() and not path.is_symlink() and path.suffix in ('.json', '.jsonl', '.log', '.md'):
        if path.stat().st_size < 10*2**20:
            chosen.setdefault(path, 'records')
for folder in ['scripts', 'liars_poker']:
    for path in (root/folder).rglob('*.py'):
        if path.is_file() and not path.is_symlink():
            chosen[path] = 'source'
for name in ['pyproject.toml', 'requirements.txt', 'REMOTE_EXPERIMENTS.md']:
    if (root/name).is_file():
        chosen[root/name] = 'source'

groups = defaultdict(lambda: dict(files=0, raw_bytes=0, compressed_bytes=0))
entries = []
started = time.monotonic()
for path, group in sorted(chosen.items()):
    compressor = zstd.ZstdCompressor(level=3).compressobj()
    digest = hashlib.sha256()
    raw = compressed = 0
    with path.open('rb') as stream:
        while chunk := stream.read(2**20):
            raw += len(chunk)
            digest.update(chunk)
            compressed += len(compressor.compress(chunk))
    compressed += len(compressor.flush())
    groups[group]['files'] += 1
    groups[group]['raw_bytes'] += raw
    groups[group]['compressed_bytes'] += compressed
    entries.append(dict(path=path.relative_to(root).as_posix(), group=group,
        bytes=raw, compressed_bytes=compressed, sha256=digest.hexdigest()))
print(json.dumps(dict(mode='dry_run_no_archive_written', compression='independent zstd level3 streams',
    groups=dict(groups), files=entries, raw_bytes=sum(x['bytes'] for x in entries),
    compressed_bytes=sum(x['compressed_bytes'] for x in entries),
    seconds=time.monotonic()-started), indent=2))
