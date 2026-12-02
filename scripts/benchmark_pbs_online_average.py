"""Restore production read-only, then time passive full-tree averages."""
import argparse
import json
import time
import torch
from scripts.check_pbs_checkpoint_cycle import setup
from scripts.pbs_direct_checkpoint import DirectCheckpoint
from scripts.pbs_six_common import OUT,atomic


@torch.no_grad()
def main(a):
    folder=OUT/a.source
    pointer=json.loads((folder/'restart/LATEST.json').read_text())
    m=json.loads((folder/'restart'/pointer['generation']/'manifest.json').read_text())
    s=setup(a);saver=DirectCheckpoint(folder/'restart',identity=m['identity'],progress=lambda **kw:print(json.dumps(kw),flush=True))
    restored=saver.restore(s);print(json.dumps(restored),flush=True)
    rows=[]
    for j in range(a.updates+2):
        if j==2:s.start_online_average(chunk=a.chunk,max_gib=60,algorithm=a.algorithm)
        tick=time.perf_counter();s.advance(1);elapsed=time.perf_counter()-tick
        avg=s.online_average
        row=dict(update=s.iteration,seconds=elapsed,averaged=j>=2,
            average_gib=avg.bytes/2**30 if avg else 0,
            average_seconds=avg.seconds if avg else 0,
            reserved_gib=avg.sparse.codec.pool.reserved/2**30 if avg else 0,
            gpu_gib=torch.cuda.memory_allocated()/2**30)
        if avg:avg.seconds=0
        rows.append(row);print(json.dumps(dict(stage='average_benchmark',**row)),flush=True)
        atomic(OUT/a.tag/'timings.json',dict(source_update=m['iteration'],rows=rows))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',default='production_uniform6_fixed10m_20261130')
    p.add_argument('--tag',default='online_average_full_benchmark_20261130');p.add_argument('--updates',type=int,default=3)
    p.add_argument('--chunk',type=int,default=16*2**20);p.add_argument('--algorithm',default='BITMAP')
    a=p.parse_args();a.full=True;main(a)
