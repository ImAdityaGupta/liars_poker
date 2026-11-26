"""Load verified, lossless opening banks without rerunning a shared solve."""
import hashlib
import json
from pathlib import Path
import torch
import zstandard as zstd
from scripts.pbs_general_block_response import Packet


def load_opening(folder,identity):
    folder=Path(folder)
    manifest=json.loads((folder.parent/'manifest.json').read_text())
    if not manifest.get('passed'):raise RuntimeError('Opening preservation did not finish verification')
    meta=torch.load(folder/'metadata.pt',map_location='cpu',weights_only=False)
    if meta['identity']!=identity:raise ValueError('Saved opening belongs to a different frozen policy')
    specs=json.loads((folder/'arrays.json').read_text());arrays={}
    for name,spec in specs.items():
        a=torch.empty(spec['shape'],dtype=getattr(torch,spec['dtype']))
        view=memoryview(a.numpy()).cast('B');digest=hashlib.sha256();at=0
        with (folder/(name+'.zst')).open('rb') as raw,zstd.ZstdDecompressor().stream_reader(raw) as reader:
            while at<len(view):
                part=view[at:at+(16<<20)];n=reader.readinto(part)
                if not n:raise EOFError('Truncated opening array')
                digest.update(part[:n]);at+=n
            if reader.read(1):raise ValueError('Unexpected data after opening array')
        if digest.hexdigest()!=spec['sha256']:raise ValueError('Saved opening checksum mismatch')
        arrays[name]=a
    return Packet(meta['topology'],arrays['mean'],arrays['sampled'],arrays['belief'],
                  meta['edges'],meta['seconds'],raw_beliefs=meta['raw_beliefs']),meta['draws']
