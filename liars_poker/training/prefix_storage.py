"""Lossless, self-contained prefix publications with optional hard-link deduplication.

Each policy directory carries all of its components; copying that directory is
sufficient for playback. The shared store is an optimization, not a dependency.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid

import numpy as np
import torch

FORMAT = 'zstd-prefix-components-v1'
CHUNK = 8 * 2**20


def _header(dtype, shape):
    return json.dumps([dtype, shape], separators=(',', ':')).encode()


def _read_component(path, entry, materialize=True):
    import zstandard as zstd
    dtype = np.dtype(entry['dtype'])
    if dtype.hasobject:
        raise ValueError('Object component forbidden')
    shape = entry['shape']
    size = int(np.prod(shape)) * dtype.itemsize
    array = np.empty(shape, dtype=dtype) if materialize else None
    target = memoryview(array).cast('B') if materialize else None
    digest = hashlib.sha256(_header(entry['dtype'], shape))
    offset = 0
    with Path(path).open('rb') as raw, zstd.ZstdDecompressor().stream_reader(raw) as reader:
        while block := reader.read(CHUNK):
            if offset + len(block) > size:
                raise IOError('Oversized prefix component')
            digest.update(block)
            if materialize:
                target[offset:offset+len(block)] = block
            offset += len(block)
    if offset != size or digest.hexdigest() != entry['sha256']:
        raise IOError('Prefix component checksum/size mismatch')
    return torch.from_numpy(array) if materialize else None


def load_prefix(directory, device='cpu'):
    directory = Path(directory)
    state = torch.load(directory/'hybrid_prefix.pt', map_location='cpu', weights_only=True)
    if state.get('storage') == FORMAT:
        tables = []
        for entry in state['components']:
            name = entry['sha256'] + '.zst'
            if len(entry['sha256']) != 64 or any(c not in '0123456789abcdef' for c in entry['sha256']):
                raise ValueError('Invalid component identity')
            tables.append(_read_component(directory/'prefix_components'/name, entry).to(device))
        return dict(version=state['version'], spec=state['spec'], average=tables)
    state['average'] = [t.to(device) for t in state['average']]
    return state


def save_prefix(directory, state, store=None):
    import zstandard as zstd
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    components = directory/'prefix_components'
    components.mkdir(exist_ok=True)
    store = Path(store) if store is not None else components
    store.mkdir(parents=True, exist_ok=True)
    entries = []
    for table in state['average']:
        array = table.detach().cpu().contiguous().numpy()
        data = memoryview(array).cast('B')
        entry = dict(dtype=array.dtype.str, shape=list(array.shape))
        digest = hashlib.sha256(_header(entry['dtype'], entry['shape']))
        digest.update(data)
        entry['sha256'] = digest.hexdigest()
        dest = store/(entry['sha256']+'.zst')
        if not dest.exists():
            temp = store/(entry['sha256']+'.'+uuid.uuid4().hex+'.tmp')
            try:
                with temp.open('wb') as raw, zstd.ZstdCompressor(level=3, threads=2, write_checksum=True).stream_writer(raw) as writer:
                    for offset in range(0, len(data), CHUNK):
                        writer.write(data[offset:offset+CHUNK])
                _read_component(temp, entry, materialize=False)
                temp.replace(dest)
            finally:
                temp.unlink(missing_ok=True)
        else:
            _read_component(dest, entry, materialize=False)
        local = components/dest.name
        if not local.exists():
            try:
                os.link(dest, local)
            except OSError:
                shutil.copyfile(dest, local)
        entries.append(entry)
    manifest = dict(version=state['version'], spec=state['spec'], storage=FORMAT, components=entries)
    temp = directory/'hybrid_prefix.pt.tmp'
    torch.save(manifest, temp)
    temp.replace(directory/'hybrid_prefix.pt')
    # Once the manifest is durable, previous components are no longer referenced.
    wanted = {e['sha256']+'.zst' for e in entries}
    for old in components.glob('*.zst'):
        if old.name not in wanted:
            old.unlink()
    return manifest


def prefix_bytes(directory):
    directory = Path(directory)
    return (directory/'hybrid_prefix.pt').stat().st_size + sum(p.stat().st_size for p in (directory/'prefix_components').glob('*.zst'))


def collect_unused(store):
    """Remove only canonical components with no policy-directory hard link."""
    for path in Path(store).glob('*.zst'):
        if path.stat().st_nlink == 1:
            path.unlink()
