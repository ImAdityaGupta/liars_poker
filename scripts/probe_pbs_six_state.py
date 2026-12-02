"""Measure real CFR state before choosing a six-ply storage representation.

Only small stratified samples are copied to the host. Lossy encodings here are
measurements, NOT changes to the running reference solver.
"""
import os
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import argparse
import gc
import math
import time
import numpy as np
import torch
import zstandard as zstd
from scripts.pbs_six_common import OUT, atomic, event, sha
from scripts.run_pbs_continuation_policy import load
from scripts.pbs_large_tree import LargeTree
from scripts.pbs_continuation_game_engine import ContinuationGameEngine


def sizes(k, depth, h):
    nodes = sum(math.comb(k, j) for j in range(depth + 1))
    frontier = math.comb(k-1, depth)
    edges = nodes-1 + sum(math.comb(k,j) for j in range(1,depth)) + math.comb(k-1,depth-1)
    return dict(nodes=nodes, edges=edges, frontiers=frontier,
                real_state_gib=edges*h*8/2**30,
                latent_state_gib=frontier*h*40/2**30)


def sample(t, rows=16384):
    z = t.reshape(-1, t.shape[-1])
    ids = torch.linspace(0, len(z)-1, min(rows,len(z)), device=z.device).long()
    return z[ids].detach().cpu().numpy()


def measure(a):
    c = zstd.ZstdCompressor(level=1)
    flat = np.ascontiguousarray(a)
    raw = flat.tobytes()
    shuffled = flat.view(np.uint8).reshape(-1,4).T.copy().tobytes()
    start=time.perf_counter(); packed=c.compress(raw); seconds=time.perf_counter()-start
    bits=c.compress(shuffled)
    # Shared per-row scales prevent tiny counterfactual reaches underflowing.
    scale=np.maximum(np.max(np.abs(flat),axis=-1,keepdims=True),np.finfo(np.float32).tiny)
    half=(flat/scale).astype(np.float16)
    restored=half.astype(np.float32)*scale
    return dict(raw_bytes=len(raw),zstd_bytes=len(packed),shuffle_zstd_bytes=len(bits),
                encode_mib_s=len(raw)/2**20/max(seconds,1e-9),
                zero_fraction=float((flat==0).mean()),
                positive_fraction=float((flat>0).mean()),
                half_scaled_zstd_bytes=len(c.compress(half.tobytes()))+len(c.compress(scale.tobytes())),
                half_max_relative_scale_error=float(np.max(np.abs(restored-flat)/scale)),
                maximum=float(np.max(flat)), minimum=float(np.min(flat)))


@torch.no_grad()
def main(a):
    d,t,c,net,path=load('game',512)
    assert torch.cuda.is_available()
    event(stage='state_probe_setup',last=a.last,depth=a.depth,updates=a.updates,matrix_sha=sha(path),
          full_six=sizes(t.shape[-1],6,len(d)))
    tree=LargeTree(t.shape[-1],a.last,0,d.device,a.depth,[])
    e=ContinuationGameEngine(tree,d,t,net=net,graph=True)
    e.leaf_rows=a.leaf_rows
    x=d.new_full((1,len(d)),1/len(d))
    start=time.perf_counter();e.compile(x,x);torch.cuda.synchronize()
    event(stage='state_probe_compiled',seconds=time.perf_counter()-start,edges=tree.e,
          peak_gib=torch.cuda.max_memory_allocated()/2**30)
    rows=[]
    for stop in a.updates:
        begin=time.perf_counter();count=stop-int(e.counter);e.advance(count);torch.cuda.synchronize()
        row=dict(update=stop,seconds_per_update=(time.perf_counter()-begin)/count,arrays={})
        for name,z in [('reg0',e.reg[0]),('reg1',e.reg[1]),('sum0',e.sums[0]),('sum1',e.sums[1]),
                       ('choice_reg',e.choice_reg),('response_reg',e.response_reg),
                       ('choice_sum',e.choice_sum),('response_sum',e.response_sum)]:
            m=measure(sample(z,a.rows));m['full_bytes']=z.numel()*z.element_size();row['arrays'][name]=m
        for name,z in [('choice',e.choice_reg),('response',e.response_reg)]:
            p=e.probabilities(z[::max(1,len(z)//a.rows)])
            row[name+'_pure_fraction']=float((p.max(1).values>=1-1e-7).float().mean())
        rows.append(row);atomic(OUT/f'state_l{a.last}_d{a.depth}.json',dict(rows=rows))
        event(stage='state_probe_result',**row)
    e.close();del e,tree;gc.collect();torch.cuda.empty_cache()
    event(stage='state_probe_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--last',type=int,default=-1);p.add_argument('--depth',type=int,default=4)
    p.add_argument('--updates',type=int,nargs='+',default=[16,128,512,2048]);p.add_argument('--rows',type=int,default=16384)
    p.add_argument('--leaf-rows',type=int,default=16384);main(p.parse_args())
