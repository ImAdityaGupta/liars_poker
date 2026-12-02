"""Finite capacity/throughput gate; can retain a small reconstructible trace."""
import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
import argparse
import math
from pathlib import Path
import time
import torch
from scripts.pbs_six_common import OUT,atomic,event,sha
from scripts.run_pbs_continuation_policy import load
from scripts.pbs_continuation_game_engine import ContinuationGameBank
from scripts.pbs_streaming_opening import StreamingOpening
from scripts.pbs_upper_trace import UpperTrace


@torch.no_grad()
def main(a):
    d,t,c,net,path=load('game',512)
    torch.set_num_threads(a.cpu_threads)
    if a.claims<69:
        t=t[:,:,:a.claims].contiguous();net=ContinuationGameBank(d,t,net.experts[:a.claims])
    x=d.new_full((1,len(d)),1/len(d));config=tuple(a.matmul) if a.matmul else None
    identity=dict(version='stream_probe_v1',claims=a.claims,precision=a.precision,algorithm=a.algorithm,
                  target_nodes=a.target_nodes,max_batch=a.max_batch,leaf_rows=a.leaf_rows,matmul=config,
                  matrix_sha=sha(path),host_mode=a.host_mode)
    folder=OUT/a.tag
    exists=(folder/'trace.json').exists()
    if exists and not a.resume:raise ValueError('Use a new probe tag or explicit --resume; existing progress retained')
    writer=UpperTrace(folder,identity,create=not exists)
    started=time.perf_counter()
    e=StreamingOpening(d,t,net,x,x,target_nodes=a.target_nodes,max_batch=a.max_batch,
                       precision=a.precision,algorithm=a.algorithm,leaf_rows=a.leaf_rows,
                       game_matmul_config=config,max_host_gib=a.host_gib,progress=event,trace_writer=None if exists else writer,
                       host_mode=a.host_mode,lazy_arena=exists)
    if exists:
        from scripts.pbs_stream_recovery import recover
        recover(e,writer,progress=event)
    expected=sum(math.comb(a.claims,j) for j in range(1,7))+sum(math.comb(a.claims,j) for j in range(1,6))+math.comb(a.claims-1,5)
    edges=e.top.tree.e+sum(p['batch']*sum(p['edges']) for p in e.plans)
    assert edges==expected,(edges,expected)
    event(stage='stream_capacity_ready',claims=a.claims,public_edges=edges,partitions=len(e.plans),
          arena_gib=e.arena.bytes/2**30 if e.arena else 0,precision=a.precision,tag=a.tag)
    import json
    timings=json.loads((folder/'timing.json').read_text())['rows'] if exists and (folder/'timing.json').exists() else []
    while e.iteration<a.updates:
        start=time.perf_counter();e.advance(1);torch.cuda.synchronize();seconds=time.perf_counter()-start
        row=dict(update=e.iteration,seconds=seconds,state_gib=e.store.bytes/2**30,
                 gpu_allocated_gib=torch.cuda.memory_allocated()/2**30,
                 gpu_reserved_gib=torch.cuda.memory_reserved()/2**30,
                 gpu_free_gib=torch.cuda.mem_get_info()[0]/2**30,
                 trace_bytes=writer.manifest['committed_bytes'])
        if e.codec.pool:row.update(pinned_reserved_gib=e.codec.pool.reserved/2**30,pinned_used_gib=e.codec.pool.used/2**30)
        timings.append(row);atomic(folder/'timing.json',dict(identity=identity,edges=edges,rows=timings))
        event(stage='stream_capacity_update',tag=a.tag,**row)
    atomic(folder/'complete.json',dict(identity=identity,updates=e.iteration,edges=edges,
                                      elapsed_seconds=time.perf_counter()-started,timing=timings))
    event(stage='stream_capacity_complete',tag=a.tag,updates=e.iteration)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--claims',type=int,default=37);p.add_argument('--updates',type=int,default=4)
    p.add_argument('--target-nodes',type=int,default=900000);p.add_argument('--max-batch',type=int,default=32)
    p.add_argument('--precision',choices=['f32','nearest','stochastic','fixed10','fixed12','fixed14','fixed12b64','rowhalf'],default='stochastic')
    p.add_argument('--algorithm',default='LZ4');p.add_argument('--host-gib',type=float,default=130)
    p.add_argument('--leaf-rows',type=int,default=16384);p.add_argument('--matmul',type=int,nargs=4)
    p.add_argument('--cpu-threads',type=int,default=8)
    p.add_argument('--host-mode',choices=['pageable','staged','pinned','slab'],default='staged')
    p.add_argument('--resume',action='store_true');p.add_argument('--tag',default='medium_37');main(p.parse_args())
