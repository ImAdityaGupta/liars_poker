"""Bounded pinned host slabs; avoid per-frame allocator power-of-two waste."""
from dataclasses import dataclass
from bisect import bisect_left,insort
import ctypes
import torch


@dataclass
class Slot:
    block:int
    offset:int
    size:int


class PinnedPool:
    def __init__(self,max_bytes=144*2**30,block_bytes=4*2**30):
        self.max_bytes,self.block_bytes=max_bytes,block_bytes
        self.blocks=[];self.free=[];self.reserved=0;self.used=0
        self.generation=0
        self.before_compact=None
        self.by_size=[];self.element_sizes={torch.uint8:1,torch.float32:4}

    def add_free(self,bi,offset,length):
        if length<=0:return
        insort(self.free[bi],(offset,length));insort(self.by_size,(length,bi,offset))

    def remove_free(self,bi,offset,length):
        rows=self.free[bi];i=bisect_left(rows,(offset,length))
        if i>=len(rows) or rows[i]!=(offset,length):raise ValueError('Missing address range')
        rows.pop(i);entry=(length,bi,offset);j=bisect_left(self.by_size,entry)
        if j>=len(self.by_size) or self.by_size[j]!=entry:raise ValueError('Missing size range')
        self.by_size.pop(j)

    def allocate(self,size,dtype=torch.uint8):
        if dtype not in self.element_sizes:self.element_sizes[dtype]=torch.empty((),dtype=dtype).element_size()
        raw=size*self.element_sizes[dtype];wanted=(raw+255)//256*256
        candidate=bisect_left(self.by_size,(wanted,-1,-1))
        if candidate==len(self.by_size):
            # Small tests need not pin GiBs. Once the pool is established,
            # large slabs share rounding slack across many distinct frames.
            target=self.block_bytes if self.reserved>=2**30 else max(64*2**20,wanted)
            capacity=1<<(max(target,wanted)-1).bit_length()
            if self.reserved+capacity>self.max_bytes:raise MemoryError('Pinned slab pool capacity guard')
            self.blocks.append(torch.empty(capacity,dtype=torch.uint8,pin_memory=True))
            self.free.append([]);self.reserved+=capacity
            self.add_free(len(self.blocks)-1,0,capacity)
            candidate=bisect_left(self.by_size,(wanted,-1,-1))
        length,bi,offset=self.by_size[candidate];self.remove_free(bi,offset,length)
        if length>wanted:self.add_free(bi,offset+wanted,length-wanted)
        self.used+=wanted;slot=Slot(bi,offset,wanted)
        value=self.blocks[bi][offset:offset+raw].view(dtype)
        return value,slot

    def release(self,slot):
        if slot is None:return
        bi=slot.block;offset=slot.offset;length=slot.size;rows=self.free[bi]
        i=bisect_left(rows,(offset,-1))
        if i and rows[i-1][0]+rows[i-1][1]>offset:raise ValueError('Overlapping release')
        if i<len(rows) and offset+length>rows[i][0]:raise ValueError('Overlapping release')
        if i and rows[i-1][0]+rows[i-1][1]==offset:
            left,n=rows[i-1];self.remove_free(bi,left,n);offset=left;length+=n
        i=bisect_left(rows,(offset,-1))
        if i<len(rows) and offset+length==rows[i][0]:
            right,n=rows[i];self.remove_free(bi,right,n);length+=n
        self.add_free(bi,offset,length);self.used-=slot.size
        if self.used<0:raise ValueError('Pinned allocation released twice')

    def trim(self,slot,size):
        wanted=(size+255)//256*256
        if wanted>slot.size:raise ValueError('Trim cannot grow an allocation')
        if wanted<slot.size:
            tail=Slot(slot.block,slot.offset+wanted,slot.size-wanted)
            slot.size=wanted;self.release(tail)

    def compact(self,frames):
        """Slide live allocations left without a second copy of the store."""
        if self.before_compact is not None:self.before_compact()
        torch.cuda.synchronize();items=[]
        for frame in frames:
            if frame is None:continue
            for name in ('payload','scale'):
                slot=getattr(frame,name+'_slot')
                if slot is not None:items.append((slot.block,slot.offset,frame,name,slot))
        items.sort(key=lambda z:(z[0],z[1]));bi=offset=0;free=[[] for _ in self.blocks]
        for old_b,old_offset,frame,name,slot in items:
            while offset+slot.size>self.blocks[bi].numel():
                if offset<self.blocks[bi].numel():free[bi].append((offset,self.blocks[bi].numel()-offset))
                bi+=1;offset=0
            if (bi,offset)>(old_b,old_offset):raise RuntimeError('Compaction would overwrite unread state')
            value=getattr(frame,name);raw=value.numel()*value.element_size()
            destination=self.blocks[bi][offset:offset+raw].view(value.dtype)
            if destination.data_ptr()!=value.data_ptr():ctypes.memmove(destination.data_ptr(),value.data_ptr(),raw)
            setattr(frame,name,destination);slot.block=bi;slot.offset=offset;offset+=slot.size
        if self.blocks:
            if offset<self.blocks[bi].numel():free[bi].append((offset,self.blocks[bi].numel()-offset))
            for rest in range(bi+1,len(self.blocks)):free[rest].append((0,self.blocks[rest].numel()))
        self.free=free;self.by_size=sorted((length,bi,offset) for bi,rows in enumerate(free) for offset,length in rows)
        if sum(s.size for *_,s in items)!=self.used:raise RuntimeError('Untracked pinned allocation during compaction')
        self.generation+=1
