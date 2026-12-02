"""Separate checkpoint checksum cost from durable filesystem throughput."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import zlib


def main(a):
    source=Path(a.source);buffer=bytearray(64*2**20)
    with source.open('rb',buffering=0) as f:assert f.readinto(buffer)==len(buffer)
    raw=memoryview(buffer);n=64;rows={}
    methods={'sha256':hashlib.sha256,'blake2b':hashlib.blake2b}
    try:
        import xxhash
        methods['xxh3_128']=xxhash.xxh3_128
    except ImportError:pass
    try:
        import blake3
        methods['blake3']=blake3.blake3
        methods['blake3_4threads']=lambda:blake3.blake3(max_threads=4)
    except ImportError:pass
    for name,factory in methods.items():
        tick=time.perf_counter();h=factory()
        for _ in range(n):h.update(raw)
        seconds=time.perf_counter()-tick
        rows[name]=dict(seconds=seconds,gib_per_second=n*len(raw)/2**30/seconds,digest=h.hexdigest())
    fd,tmp=tempfile.mkstemp(prefix='checkpoint_io_probe_',dir=source.parent)
    total=4*2**30;read=write=sync=0.;tick=time.perf_counter()
    try:
        with os.fdopen(fd,'wb',buffering=0) as dst,source.open('rb',buffering=0) as src:
            for i in range(total//len(raw)):
                t=time.perf_counter();assert src.readinto(buffer)==len(raw);read+=time.perf_counter()-t
                t=time.perf_counter();left=raw
                while left:left=left[dst.write(left):]
                write+=time.perf_counter()-t
                if (i+1)*len(raw)%2**30==0:
                    t=time.perf_counter();os.fsync(dst.fileno());sync+=time.perf_counter()-t
                    if hasattr(os,'posix_fadvise'):
                        os.posix_fadvise(dst.fileno(),0,0,os.POSIX_FADV_DONTNEED)
                        os.posix_fadvise(src.fileno(),0,0,os.POSIX_FADV_DONTNEED)
        rows['durable_copy_4gib']=dict(wall_seconds=time.perf_counter()-tick,read_seconds=read,
                                     write_seconds=write,fsync_seconds=sync)
    finally:Path(tmp).unlink(missing_ok=True)
    text=json.dumps(rows);print(text,flush=True)
    if a.output:Path(a.output).write_text(text)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('--output');main(p.parse_args())
