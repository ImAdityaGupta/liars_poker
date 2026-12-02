"""Prove a consumed DMA slab is released before allocating its replacement."""
import json
from types import SimpleNamespace
import torch
from scripts.pbs_state_prefetch import StatePrefetch

def main():
    torch.cuda.init()
    p=StatePrefetch()
    def frame(mib,value):
        return SimpleNamespace(payload=torch.full((mib*2**20,),value,dtype=torch.uint8,pin_memory=True),scale=None)
    a=frame(256,17);b=frame(320,29)
    p.schedule(0,{'x':a});slot=p.acquire(0)
    torch.testing.assert_close(slot['views']['x']['payload'],a.payload.cuda(),atol=0,rtol=0)
    p.release(slot);del slot
    torch.cuda.synchronize();torch.cuda.empty_cache()
    before=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
    p.schedule(1,{'x':b});slot=p.acquire(1)
    torch.cuda.synchronize()
    peak=torch.cuda.max_memory_allocated()
    # With retained old aliases, the growth would need another320MiB instead
    # of replacing the256MiB slab. Allow allocator rounding, not two slabs.
    assert peak-before<100*2**20,(before,peak)
    torch.testing.assert_close(slot['views']['x']['payload'],b.payload.cuda(),atol=0,rtol=0)
    p.release(slot);p.clear()
    print(json.dumps(dict(passed=True,incremental_peak_mib=(peak-before)/2**20)))

if __name__=='__main__':main()
