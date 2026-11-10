"""Stream proposed backup through compression into a byte counter; store nothing."""
import argparse
import json
from pathlib import Path
import tarfile
import time
import zstandard as zstd


class Counter:
    def __init__(self): self.size=0
    def write(self,data): self.size+=len(data); return len(data)
    def flush(self): pass


def main():
    ap=argparse.ArgumentParser();ap.add_argument('role',choices=['forks','meta']);a=ap.parse_args()
    base=Path('/root/liars_poker/artifacts')
    root=base/('showdown_rank6_hybrid45_20261031' if a.role=='forks' else 'showdown_2v5_meta_20261031')
    if a.role=='forks':
        names=['4v5-control/snapshots/00040000i/average_policy',
               '5v4-hybrid/snapshots/00037000i/average_policy']
    else:
        names=['baseline','solves/p1_07/policy_02000','solves/p2_07/policy_02000',
               'long_solve/solves/p1_04/policy_04000','long_solve/solves/p2_04/policy_08000']
    selected=[root/name for name in names]
    for p in selected:assert (p/'metadata.json').exists(),p
    records=[p for p in root.rglob('*') if p.is_file() and
             p.suffix in ('.json','.jsonl','.log','.csv','.md','.txt','.yaml','.yml') and
             not any(p.is_relative_to(q) for q in selected)]
    start=time.monotonic();sink=Counter()
    with zstd.ZstdCompressor(level=3,threads=0).stream_writer(sink,closefd=False) as stream:
        with tarfile.open(fileobj=stream,mode='w|',dereference=False) as tar:
            for p in selected:tar.add(p,arcname=str(p.relative_to(base)))
            for p in records:tar.add(p,arcname=str(p.relative_to(base)),recursive=False)
    print(json.dumps(dict(role=a.role,selected=[str(p.relative_to(base)) for p in selected],
        record_files=len(records),record_bytes=sum(p.stat().st_size for p in records),
        compressed_bytes=sink.size,seconds=time.monotonic()-start,
        method='Zstd level3 tar stream, preserving hardlinks, bytes counted and discarded; no archive created')))


if __name__=='__main__':main()
