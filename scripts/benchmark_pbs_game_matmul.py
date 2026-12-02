"""Numerical and throughput sweep for rich leaf contractions, not training."""
import argparse
import time
import torch
from scripts.pbs_game_matmul import game_bmm
from scripts.pbs_six_common import OUT,atomic,event


@torch.no_grad()
def bench(fn,iterations=50):
    for _ in range(3):fn()
    torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):fn()
    for _ in range(3):g.replay()
    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):g.replay()
    end.record();end.synchronize()
    return start.elapsed_time(end)/iterations/1000


def main():
    assert torch.cuda.is_available();torch.set_num_threads(1);torch.manual_seed(291129)
    torch.set_float32_matmul_precision('highest')
    configs=[(32,64,32,4),(64,64,32,4),(64,64,64,4),(64,128,32,4),
             (128,64,32,4),(128,64,64,4),(128,128,32,8),(64,128,64,8),(128,128,64,8)]
    records=[]
    for n in (1024,4096,16384,65536):
        a=torch.rand(5,n,246,device='cuda');b=torch.randn(5,246,246,device='cuda')*.001
        expected=torch.bmm(a,b);out=torch.empty_like(expected)
        base=bench(lambda:torch.bmm(a,b,out=out))
        for cfg in configs:
            try:
                game_bmm(a,b,out,cfg);torch.cuda.synchronize()
            except Exception as exc:
                if 'out of resource' not in str(exc).lower():raise
                event(stage='game_matmul_infeasible',rows=n,config=cfg,error=str(exc));continue
            err=float((out-expected).abs().max())
            torch.testing.assert_close(out,expected,atol=2e-7,rtol=2e-4)
            sec=bench(lambda:game_bmm(a,b,out,cfg))
            record=dict(rows=n,config=cfg,seconds=sec,baseline_seconds=base,speedup=base/sec,max_error=err)
            records.append(record);event(stage='game_matmul_benchmark',**record)
        atomic(OUT/'game_matmul.json',dict(rows=records))


if __name__=='__main__':main()
