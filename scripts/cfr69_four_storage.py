"""Lossless block storage and batched CPU/GPU access for four-claim values.

Dense columns hold all compatible hand pairs. Responder columns hold exact
CALL masks plus only raising-hand rows. Missing data always raises an error.
No compression or disk reads occur inside the CFR lookup loop.
"""
from __future__ import annotations
import ctypes
import hashlib
import io
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import torch
import zstandard as zstd


def save_json(path, data):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2))
    os.replace(temp, path)


def pair_digest(pairs):
    return hashlib.sha256(np.asarray(pairs, dtype='<i2').tobytes()).hexdigest()


class ColumnWriter:
    """Independent atomic blocks; restart reuses blocks by stable task key."""
    def __init__(self, path, pairs, n_claims, n_hands, kind, source):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.pairs = np.asarray(pairs, np.int16)
        self.n = n_hands
        self.publics = math.comb(n_claims, 4)
        if kind not in ('dense', 'responder') or n_hands > 128:
            raise ValueError('Unsupported storage schema')
        self.header = dict(version=1, kind=kind, n_claims=n_claims, n_hands=n_hands,
                           publics=self.publics, pairs=len(pairs), pair_sha256=pair_digest(pairs),
                           public_order='lexicographic-four-combinations', utility='P1',
                           dtype='float16', source=source)
        hp = self.path / 'header.json'
        if hp.exists():
            if json.loads(hp.read_text()) != self.header:
                raise ValueError('Column identity or hand ordering changed')
        else:
            save_json(hp, self.header)

    def write(self, key, public, values, first_actions=None, call_values=None):
        key = str(key)
        if not key.replace('_', '').isalnum():
            raise ValueError('Block key must be alphanumeric')
        public = np.asarray(public, dtype=np.int32)
        values = np.asarray(values, dtype=np.float16)
        if (public.ndim != 1 or len(np.unique(public)) != len(public) or
                (public < 0).any() or (public >= self.publics).any() or
                values.shape != (len(public), len(self.pairs)) or
                not np.isfinite(values).all() or np.abs(values).max(initial=0) > 1):
            raise ValueError('Invalid continuation block')
        arrays = {'public': public}
        raising_rows = 0
        if self.header['kind'] == 'dense':
            arrays['values'] = values
        else:
            actions = np.asarray(first_actions)
            if actions.shape != (len(public), self.n) or (actions < -1).any() or (actions >= self.header['n_claims']).any():
                raise ValueError('Missing responder hand choices')
            raises = actions >= 0
            calls = ~raises[:, self.pairs[:, 0]]
            if call_values is None or not np.array_equal(values[calls], np.asarray(call_values, np.float16)[calls]):
                raise ValueError('CALL values must match exact P1 payoff')
            masks = np.zeros((len(public), 2), np.uint64)
            for hand in range(self.n):
                masks[:, hand//64] |= raises[:, hand].astype(np.uint64) << np.uint64(hand%64)
            offsets = np.r_[0, np.cumsum(raises.sum(1), dtype=np.int64)]
            raising_rows = int(offsets[-1])
            compact = np.zeros((raising_rows, self.n), np.float16)
            # Vectorized compatible-pair scatter; impossible pairs stay unused.
            rank = np.cumsum(raises, axis=1)-1
            rr, pp = np.nonzero(raises[:, self.pairs[:, 0]])
            compact[offsets[rr]+rank[rr, self.pairs[pp, 0]], self.pairs[pp, 1]] = values[rr, pp]
            arrays.update(masks=masks, offsets=offsets[:-1], values=compact)
        memory = io.BytesIO()
        np.savez(memory, **arrays)
        compressed = zstd.ZstdCompressor(level=3, write_checksum=True).compress(memory.getvalue())
        digest = hashlib.sha256(compressed).hexdigest()
        metadata = dict(file=f'{key}.npz.zst', sha256=digest, public=public.tolist(), raising_rows=raising_rows)
        manifest = self.path / f'{key}.json'
        if manifest.exists():
            if json.loads(manifest.read_text()) != metadata:
                raise ValueError('Restart block does not match saved block')
            if hashlib.sha256((self.path / metadata['file']).read_bytes()).hexdigest() != digest:
                raise ValueError('Saved block is corrupt')
            return
        if (self.path / 'complete.json').exists():
            raise ValueError('Cannot append to finalized column')
        target = self.path / metadata['file']
        temp = target.with_suffix('.tmp')
        temp.write_bytes(compressed)
        os.replace(temp, target)
        save_json(manifest, metadata)

    def finish(self, allow_partial=False):
        blocks = [json.loads(p.read_text()) for p in sorted(self.path.glob('*.json'))
                  if p.name not in ('header.json', 'complete.json')]
        present = np.zeros(self.publics, bool)
        for block in blocks:
            ids = np.asarray(block['public'])
            if present[ids].any():
                raise ValueError('Overlapping public-history blocks')
            present[ids] = True
        if not allow_partial and not present.all():
            raise ValueError('Incomplete continuation column')
        result = dict(blocks=blocks, completed=int(present.sum()), complete=bool(present.all()),
                      raising_rows=sum(b['raising_rows'] for b in blocks))
        save_json(self.path / 'complete.json', result)
        return result


class FourValueStore:
    """Single-CUDA-stream lookup; pinned staging buffers are reused safely."""
    def __init__(self, n_claims, n_hands, pairs, truth, last, library, threads=20, include_j=True, dense_columns=None):
        self.k, self.n = n_claims, n_hands
        self.publics = math.comb(n_claims, 4)
        self.pairs = np.ascontiguousarray(pairs, dtype=np.int16)
        self.last = np.ascontiguousarray(last, dtype=np.uint8)
        self.truth = np.ascontiguousarray(truth, dtype=np.uint8)
        if (not 4 <= n_claims <= 255 or not 1 <= n_hands <= 128 or
                self.pairs.ndim != 2 or self.pairs.shape[1] != 2 or not len(self.pairs) or
                (self.pairs < 0).any() or (self.pairs >= n_hands).any() or
                len(np.unique(self.pairs,axis=0)) != len(self.pairs) or
                self.last.shape != (self.publics,) or (self.last >= n_claims).any() or
                self.truth.shape != (n_claims,n_hands,n_hands)):
            raise ValueError('Invalid store dimensions or hand indexing')
        # The native gather reads this array on the CPU. Pin only the small
        # transfer buffers: pinning 45.6 GiB here adds substantial startup work.
        self.dense_columns = (2 if include_j else 1) if dense_columns is None else int(dense_columns)
        if not 1 <= self.dense_columns <= 8:raise ValueError('Need 1..8 dense columns')
        self.dense = torch.from_numpy(np.empty((self.publics, len(pairs), self.dense_columns), dtype=np.float16))
        self.present = np.zeros(self.publics, np.uint8)
        self.extra = []
        self.sources = []
        self.threads = threads
        self.capacity = 0
        self.calls = self.rows = 0
        self.lookup_seconds = 0.
        fn = ctypes.CDLL(str(library)).cfr69_four_lookup
        ptr, i64, i32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_int
        fn.argtypes = [ptr, ptr, ptr, ptr, ptr, i64, i32, i32, i32, ptr, ptr, ptr, ptr, ptr, ptr, i64, i32, i32]
        fn.restype = ctypes.c_int64
        self.native = fn
        self._pointers()

    @property
    def menu_options(self):
        return self.dense_columns + 1 + len(self.extra)

    def _pointers(self):
        self.offset_ptr = np.asarray([x['offsets'].ctypes.data for x in self.extra], dtype=np.uintp)
        self.mask_ptr = np.asarray([x['masks'].ctypes.data for x in self.extra], dtype=np.uintp)
        self.value_ptr = np.asarray([x['values'].data_ptr() for x in self.extra], dtype=np.uintp)
        self.capacity = 0

    def load(self, path, slot=None, allow_partial=False):
        path = Path(path)
        header = json.loads((path/'header.json').read_text())
        manifest = json.loads((path/'complete.json').read_text())
        if (header['version'] != 1 or header['n_claims'] != self.k or header['n_hands'] != self.n or
                header['pair_sha256'] != pair_digest(self.pairs) or header['utility'] != 'P1' or
                header['public_order'] != 'lexicographic-four-combinations' or header['dtype'] != 'float16'):
            raise ValueError('Incompatible continuation column')
        if not manifest['complete'] and not allow_partial:
            raise ValueError('Partial columns cannot be used for training')
        sparse = header['kind'] == 'responder'
        if sparse:
            entry = dict(offsets=np.full(self.publics, -1, np.int64),
                         masks=np.zeros((self.publics, 2), np.uint64),
                         values=torch.empty((manifest['raising_rows'], self.n), dtype=torch.float16))
        elif slot not in range(self.dense_columns):
            raise ValueError('A dense column needs a valid baseline slot')
        seen = np.zeros(self.publics, bool)
        at = 0
        for block in manifest['blocks']:
            payload = (path/block['file']).read_bytes()
            if hashlib.sha256(payload).hexdigest() != block['sha256']:
                raise ValueError('Continuation block checksum failed')
            with np.load(io.BytesIO(zstd.ZstdDecompressor().decompress(payload))) as data:
                ids = data['public']
                if ids.tolist() != block['public'] or seen[ids].any():
                    raise ValueError('Block ordering/coverage mismatch')
                seen[ids] = True
                if sparse:
                    entry['offsets'][ids] = data['offsets']+at
                    entry['masks'][ids] = data['masks']
                    size = len(data['values'])
                    entry['values'][at:at+size].copy_(torch.from_numpy(data['values']))
                    at += size
                else:
                    self.dense.numpy()[ids, :, slot] = data['values']
                    self.present[ids] |= 1 << slot
        if int(seen.sum()) != manifest['completed'] or (manifest['complete'] and not seen.all()):
            raise ValueError('Manifest coverage is incorrect')
        if sparse:
            if at != manifest['raising_rows']:
                raise ValueError('Compact row count mismatch')
            self.extra.append(entry)
            self._pointers()
        self.sources.append(header)

    def lookup(self, public, pair, selected=None):
        count = public.numel()
        if public.ndim != 1 or pair.shape != public.shape or (selected is not None and selected.shape != public.shape):
            raise ValueError('Leaf queries must be matching vectors')
        if count == 0:
            shape = (0,) if selected is not None else (0, self.menu_options)
            return torch.empty(shape, device=public.device)
        if count > self.capacity:
            torch.cuda.synchronize()
            self.capacity = count
            self.cpu_index = torch.empty(count, dtype=torch.int64, pin_memory=True)
            self.cpu_selected = torch.empty(count, dtype=torch.int32, pin_memory=True)
            self.cpu_output = torch.empty((count, self.menu_options), dtype=torch.float16, pin_memory=True)
        start = time.perf_counter()
        # Blocking D2H also orders the previous use of the pinned output buffer
        # on this stream before the native code overwrites it.
        flat = public.long()*len(self.pairs)+pair.long()
        flat = torch.where((pair < 0) | (pair >= len(self.pairs)), -1, flat)
        self.cpu_index[:count].copy_(flat)
        selection = None
        if selected is not None:
            self.cpu_selected[:count].copy_(selected.to(torch.int32))
            selection = self.cpu_selected.data_ptr()
        errors = self.native(self.dense.data_ptr(), self.present.ctypes.data, self.pairs.ctypes.data,
                             self.last.ctypes.data, self.truth.ctypes.data, self.publics, self.n,
                             len(self.pairs), len(self.extra), self.offset_ptr.ctypes.data,
                             self.mask_ptr.ctypes.data, self.value_ptr.ctypes.data,
                             self.cpu_index.data_ptr(), selection, self.cpu_output.data_ptr(), count, self.threads, self.dense_columns)
        if errors:
            raise ValueError(f'{errors} invalid/missing continuation queries')
        output = (self.cpu_output.view(-1)[:count] if selected is not None else self.cpu_output[:count])
        result = output.to(public.device, non_blocking=True).float()
        self.calls += 1
        self.rows += count
        self.lookup_seconds += time.perf_counter()-start
        return result
