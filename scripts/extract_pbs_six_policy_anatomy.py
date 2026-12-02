"""CPU-only extraction from a copied upper.trace: root and first-response policy anatomy.

Reads a local copy of the production trace (no VM access, no training changes) and
writes one compressed NumPy archive with:
  * P1's current root strategy for every hand at every update,
  * P2's deal-weighted first-response marginals for every opening at every update,
  * per-update P2 movement and support statistics,
  * the new-window linear averages (weights restart at 1 after the reset) and the
    old-window average at the reset, for both P1 roots and P2 first responses.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import time

import numpy as np
import torch
import zstandard as zstd

K = 69
OFFSETS = [K*c - c*(c-1)//2 for c in range(K)]


def main(folder, output):
    begun = time.perf_counter()
    manifest = json.loads((folder/'trace.json').read_text())
    env = torch.load(folder/'environment.pt', map_location='cpu', weights_only=True)
    d = env['d'].double().numpy(); d /= d.sum()
    counts = env['hand_counts'].numpy().astype(np.int8)
    w1 = d.sum(1); w2 = d.sum(0)
    records = manifest['records']
    n = len(records); h = len(d)
    p1_root = np.zeros((n, K, h), np.float32)
    p1_after = np.zeros((n, K, h), np.float32)
    resp = np.zeros((n, 2415), np.float32)          # P2 marginal given opening, deal + P1-current weighted
    move_prior = np.zeros((n, K), np.float32)        # P2 L1 change per opening, weighted by P2 hand prior
    move_post = np.zeros((n, K), np.float32)         # same, weighted by P2's posterior given that opening
    support_p1 = np.zeros(n, np.float32)             # deal-weighted number of root actions with p > 1e-7
    support_p2 = np.zeros((n, 12), np.float32)       # deal-weighted support size of P2 response to main openings
    starts = np.zeros(n, np.int32)
    sum0 = np.zeros((K, h)); sum1 = np.zeros((2415, h)); total = 0.; start = None
    old0 = old1 = None; old_total = None
    prev1 = None
    codec = zstd.ZstdDecompressor()
    with (folder/'upper.trace').open('rb') as f:
        for i, rec in enumerate(records):
            f.seek(rec['offset']); blob = f.read(rec['bytes'])
            if hashlib.sha256(blob).hexdigest() != rec['sha256']:
                raise RuntimeError(f'hash mismatch at record {i}')
            raw = codec.decompress(blob); m = struct.unpack('<Q', raw[:8])[0]
            header = json.loads(raw[8:8+m]); off = 8+m; arrays = []
            for shape in header['shapes']:
                c = int(np.prod(shape))
                arrays.append(np.frombuffer(raw, np.float32, count=c, offset=off).reshape(shape)); off += 4*c
            p0, p1, p0b = arrays
            p1_root[i] = p0; p1_after[i] = p0b
            window = header['metadata'].get('average_start', header['metadata'].get('stage_start', 0))
            starts[i] = window
            if window != start:
                if start is not None:
                    old0 = sum0/total; old1 = sum1/total; old_total = i
                sum0 = np.zeros((K, h)); sum1 = np.zeros((2415, h)); total = 0.; start = window
            weight = i-start+1
            sum0 += weight*p0; sum1 += weight*p1; total += weight
            post = p0@d                                   # (K, h2): joint weight of opening c and P2 hand
            for c in range(K):
                q = p1[OFFSETS[c]:OFFSETS[c]+K-c]
                pc = post[c]; mass = pc.sum()
                resp[i, OFFSETS[c]:OFFSETS[c]+K-c] = q@(pc/mass) if mass > 0 else q@w2
                if prev1 is not None:
                    dq = np.abs(q-prev1[OFFSETS[c]:OFFSETS[c]+K-c]).sum(0)
                    move_prior[i, c] = dq@w2
                    if mass > 0: move_post[i, c] = dq@(pc/mass)
                if c < 12:
                    support_p2[i, c] = (q > 1e-7).sum(0)@w2
            support_p1[i] = (p0 > 1e-7).sum(0)@w1
            prev1 = p1.copy()
            if (i+1) % 250 == 0:
                print(json.dumps(dict(read=i+1, seconds=round(time.perf_counter()-begun, 1))), flush=True)
    last_p1 = prev1
    np.savez_compressed(output, d=d, counts=counts, starts=starts, p1_root=p1_root,
                        p1_after=p1_after, resp=resp, move_prior=move_prior, move_post=move_post,
                        support_p1=support_p1, support_p2=support_p2,
                        new_avg0=sum0/total, new_avg1=sum1/total, new_window_start=start,
                        new_window_records=n-start, old_avg0=old0, old_avg1=old1,
                        old_window_records=old_total, last_p1=last_p1, truth=env['truth'].numpy())
    print(json.dumps(dict(records=n, new_window_start=start, seconds=time.perf_counter()-begun)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path); p.add_argument('output', type=Path)
    a = p.parse_args(); main(a.folder, a.output)
