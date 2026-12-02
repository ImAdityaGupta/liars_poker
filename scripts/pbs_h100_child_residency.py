"""Benchmark-only exact child-page residency, with explicit host flush.

Host frames are stale while enabled. Checkpointing, export and growth must be
performed only after close(). Production use needs an integrated flush hook.
"""
import torch


class ResidentChildPages:
    def __init__(self,manager,budget,headroom=12*2**30):
        torch.cuda.synchronize()
        self.pages=manager.pages;self.resident={};self.bytes=0;self.closed=False
        self.original_begin=self.pages.begin;self.original_finish=self.pages.finish
        self.original_gpu=self.pages.gpu
        for key,page in self.pages.pages.items():
            n=page.host.numel()
            if self.bytes+n>budget or torch.cuda.mem_get_info()[0]<n+headroom:continue
            self.resident[key]=(page,page.host.to('cuda'));self.bytes+=n
        torch.cuda.synchronize();self.active_resident=False
        self.pages.begin=self.begin;self.pages.finish=self.finish

    def begin(self,key,groups):
        cached=self.resident.get(key);self.active_resident=cached is not None
        if cached is None:
            self.pages.gpu=self.original_gpu
            result=self.original_begin(key,groups);self.original_gpu=self.pages.gpu
            return result
        page,gpu=cached
        if self.pages.pages.get(key) is not page or page.keys!=tuple(g['key'] for g in groups):
            raise RuntimeError('Resident child topology changed; flush before growth')
        if page.generation!=self.pages.store.codec.pool.generation:
            raise RuntimeError('Host pool moved; flush resident children before compaction')
        self.pages.gpu=gpu;self.pages.active=page;self.pages.hits+=1
        return True

    def finish(self,seat,defer=False):
        if not self.active_resident:return self.original_finish(seat,defer)

    def close(self):
        if self.closed:return
        torch.cuda.synchronize()
        for page,gpu in self.resident.values():page.host.copy_(gpu,non_blocking=True)
        torch.cuda.synchronize()
        self.pages.begin=self.original_begin;self.pages.finish=self.original_finish
        self.pages.gpu=self.original_gpu;self.resident.clear();self.closed=True
        torch.cuda.empty_cache()
