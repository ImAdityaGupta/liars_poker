"""Separate PCIe, host copying and allocation costs at production frame sizes."""
import time
import torch
from scripts.pbs_six_common import OUT,atomic,event


def timed(fn,repeats=5):
    fn();torch.cuda.synchronize();begin=time.perf_counter()
    for _ in range(repeats):fn()
    torch.cuda.synchronize();return (time.perf_counter()-begin)/repeats


def main():
    assert torch.cuda.is_available();rows=[]
    for mib in (64,256,768):
        n=mib*2**20;gpu=torch.zeros(n,device='cuda',dtype=torch.uint8)
        other=torch.empty_like(gpu);pinned=torch.empty(n,dtype=torch.uint8,pin_memory=True)
        host=torch.empty(n,dtype=torch.uint8);host.zero_()
        for threads in (1,4,8,16,24):
            torch.set_num_threads(threads)
            tasks={'d2h_pageable_new':lambda:gpu.cpu(),'d2h_pageable_reuse':lambda:host.copy_(gpu),
                   'd2h_pinned_reuse':lambda:pinned.copy_(gpu,non_blocking=True),
                   'h2d_pageable_reuse':lambda:other.copy_(host,non_blocking=True),
                   'h2d_pinned_reuse':lambda:other.copy_(pinned,non_blocking=True),
                   'host_copy':lambda:host.copy_(pinned)}
            for name,fn in tasks.items():
                seconds=timed(fn)
                row=dict(mib=mib,threads=threads,operation=name,seconds=seconds,gbs=n/1e9/seconds)
                rows.append(row);event(stage='frame_transport',**row)
            atomic(OUT/'frame_transport.json',dict(rows=rows))
        del gpu,other,pinned,host;torch.cuda.empty_cache()


if __name__=='__main__':main()
