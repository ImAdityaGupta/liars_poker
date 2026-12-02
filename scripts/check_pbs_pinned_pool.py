"""Exercise relocation, gaps, growth and typed views without large memory."""
from types import SimpleNamespace
import torch
from scripts.pbs_pinned_pool import PinnedPool
from scripts.pbs_six_common import event,OUT,atomic


def main():
    torch.set_num_threads(4);pool=PinnedPool(max_bytes=256*2**20,block_bytes=64*2**20);frames=[]
    for i in range(12):
        value,slot=pool.allocate((i%4+3)*2**20);value.fill_(i+1)
        frames.append(SimpleNamespace(payload=value,payload_slot=slot,scale=None,scale_slot=None))
    for cycle in range(5):
        for i in range(cycle%3,12,3):
            frame=frames[i];value,slot=pool.allocate((7+i%3)*2**20);value.fill_(i+1)
            pool.release(frame.payload_slot);frame.payload=value;frame.payload_slot=slot
        pool.compact(frames)
        for i,frame in enumerate(frames):assert bool((frame.payload==i+1).all())
        for frame in frames[cycle%3::3]:
            size=max(1024,frame.payload.numel()//2);pool.trim(frame.payload_slot,size)
            frame.payload=frame.payload[:size]
    assert pool.used==sum(f.payload_slot.size for f in frames)
    event(stage='pinned_pool_passed',used_bytes=pool.used,reserved_bytes=pool.reserved)
    atomic(OUT/'pinned_pool_parity.json',dict(passed=True,used_bytes=pool.used,reserved_bytes=pool.reserved))


if __name__=='__main__':main()
