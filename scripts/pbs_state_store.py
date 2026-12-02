"""Lossless block compression around an explicitly chosen tensor encoding.

Never materializes an entire study archive in a BytesIO. Each block verifies its
Zstandard checksum on decode. A store may contain FP32 tensors or scaled-half
payloads; quantization belongs to the GPU codec, not to this storage layer.
"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct
import zstandard as zstd


@dataclass
class PackedBlocks:
    raw_bytes: int
    block_bytes: int
    chunks: list

    @property
    def compressed_bytes(self):return sum(map(len,self.chunks))


class BlockCodec:
    def __init__(self,workers=16,block_bytes=16*1024**2,level=1):
        self.workers,self.block_bytes,self.level=workers,block_bytes,level
        self.pool=ThreadPoolExecutor(max_workers=workers)

    def encode(self,buffer):
        raw=memoryview(buffer).cast('B')
        def work(start):
            return zstd.ZstdCompressor(level=self.level,write_checksum=True).compress(raw[start:start+self.block_bytes])
        chunks=list(self.pool.map(work,range(0,len(raw),self.block_bytes)))
        return PackedBlocks(len(raw),self.block_bytes,chunks)

    def decode_into(self,packed,buffer):
        raw=memoryview(buffer).cast('B')
        if len(raw)!=packed.raw_bytes:raise ValueError('State buffer has wrong length')
        def work(item):
            i,chunk=item;start=i*packed.block_bytes
            data=zstd.ZstdDecompressor().decompress(chunk,max_output_size=packed.block_bytes)
            if len(data)!=min(packed.block_bytes,len(raw)-start):raise ValueError('Truncated state block')
            raw[start:start+len(data)]=data
        list(self.pool.map(work,enumerate(packed.chunks)))

    def close(self):self.pool.shutdown(wait=True)


def write_packed(path,packed,metadata):
    """Atomic individual partition artifact; existing file remains until valid."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    header=dict(metadata=metadata,raw_bytes=packed.raw_bytes,block_bytes=packed.block_bytes,
                sizes=list(map(len,packed.chunks)),sha256=[hashlib.sha256(c).hexdigest() for c in packed.chunks])
    encoded=json.dumps(header,allow_nan=False).encode()
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('wb') as f:
        f.write(b'PBSCHNK1');f.write(struct.pack('<Q',len(encoded)));f.write(encoded)
        for chunk in packed.chunks:f.write(chunk)
        f.flush()
        import os
        os.fsync(f.fileno())
    tmp.replace(path)


def read_packed(path):
    with Path(path).open('rb') as f:
        if f.read(8)!=b'PBSCHNK1':raise ValueError('Not a partition archive')
        n=struct.unpack('<Q',f.read(8))[0]
        if n>16*1024**2:raise ValueError('Invalid partition header size')
        header=json.loads(f.read(n));chunks=[]
        for size,expected in zip(header['sizes'],header['sha256']):
            chunk=f.read(size)
            if len(chunk)!=size or hashlib.sha256(chunk).hexdigest()!=expected:raise ValueError('Corrupt partition archive')
            chunks.append(chunk)
        if f.read(1):raise ValueError('Unexpected trailing partition data')
    return PackedBlocks(header['raw_bytes'],header['block_bytes'],chunks),header['metadata']
