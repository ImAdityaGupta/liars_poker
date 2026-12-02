"""CPU parity and fragmented-pool benchmark; no CUDA work is performed."""
from bisect import bisect_left
import json
import random
import time
from unittest.mock import patch
import torch
from scripts.pbs_pinned_pool import PinnedPool,Slot
from scripts.pbs_six_common import OUT,atomic


class SlowPool(PinnedPool):
    """Previous best-fit scan and complete free-list merge as a reference."""
    def allocate(self,size,dtype=torch.uint8):
        raw=size*torch.empty((),dtype=dtype).element_size();wanted=(raw+255)//256*256;candidate=None
        for bi,rows in enumerate(self.free):
            for ri,(offset,length) in enumerate(rows):
                if length>=wanted and (candidate is None or length<candidate[0]):candidate=(length,bi,ri,offset)
        if candidate is None:
            target=self.block_bytes if self.reserved>=2**30 else max(64*2**20,wanted)
            capacity=1<<(max(target,wanted)-1).bit_length()
            if self.reserved+capacity>self.max_bytes:raise MemoryError()
            self.blocks.append(torch.empty(capacity,dtype=torch.uint8,pin_memory=True))
            self.free.append([(0,capacity)]);self.reserved+=capacity
            candidate=(capacity,len(self.blocks)-1,0,0)
        length,bi,ri,offset=candidate;self.free[bi].pop(ri)
        if length>wanted:self.free[bi].insert(ri,(offset+wanted,length-wanted))
        self.used+=wanted;slot=Slot(bi,offset,wanted)
        return self.blocks[bi][offset:offset+raw].view(dtype),slot

    def release(self,slot):
        if slot is None:return
        rows=self.free[slot.block];rows.append((slot.offset,slot.size));rows.sort();merged=[]
        for offset,length in rows:
            if merged and merged[-1][0]+merged[-1][1]==offset:
                start,prior=merged[-1];merged[-1]=(start,prior+length)
            else:merged.append((offset,length))
        self.free[slot.block]=merged;self.used-=slot.size
        if self.used<0:raise ValueError('double release')


def exercise(cls):
    rng=random.Random(291129);pool=cls(max_bytes=512*2**20,block_bytes=64*2**20)
    frames=[];locations=[]
    start=time.perf_counter()
    for i in range(16000):
        value,slot=pool.allocate(rng.randrange(1,33)*256);frames.append((value,slot))
    for i in range(0,len(frames),2):pool.release(frames[i][1]);frames[i]=None
    fragmented=time.perf_counter()
    for cycle in range(4000):
        index=rng.randrange(len(frames))
        if frames[index] is not None:
            pool.release(frames[index][1]);frames[index]=None
        value,slot=pool.allocate(rng.randrange(1,65)*256)
        value.fill_(cycle%251);frames[index]=(value,slot)
        locations.append((slot.block,slot.offset,slot.size))
        if cycle%3==0:
            pool.trim(slot,max(256,slot.size//2));frames[index]=(value[:slot.size],slot)
    seconds=time.perf_counter()-fragmented
    for value,slot in (v for v in frames if v is not None):assert value.numel()==slot.size
    assert pool.used==sum(v[1].size for v in frames if v is not None)
    return dict(seconds=seconds,total_seconds=time.perf_counter()-start,used=pool.used,free_ranges=sum(map(len,pool.free))),locations,pool.free


if __name__=='__main__':
    torch.set_num_threads(2);empty=torch.empty
    def cpu_empty(*args,**kwargs):kwargs.pop('pin_memory',None);return empty(*args,**kwargs)
    with patch('torch.empty',cpu_empty):
        old,lo,fo=exercise(SlowPool);new,ln,fn=exercise(PinnedPool)
    assert lo==ln and fo==fn,(old,new)
    out=dict(passed=True,old=old,new=new,speedup=old['seconds']/new['seconds'])
    atomic(OUT/'pinned_pool_index.json',out);print(json.dumps(out))
