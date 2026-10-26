"""Temporary GPU cache of a frozen strategy reservoir for average-policy fitting.

Draw indices on the original device: this preserves the original RNG stream
and exact sampled rows while moving the large gathers off the CPU.
"""
import time
import torch


class FrozenStrategySamples:
    def __init__(self, buffer, device='cuda', reserve_bytes=4*1024**3):
        self.buffer = buffer
        self.size = buffer.size
        self.device = torch.device(device)
        self.index_device = buffer.device
        tensors = (buffer.features,buffer.targets,buffer.legal_masks,buffer.weights)
        needed = sum(v[:self.size].numel()*v.element_size() for v in tensors)
        total = torch.cuda.get_device_properties(self.device).total_memory
        self.cached = needed+reserve_bytes < total-torch.cuda.memory_allocated(self.device)
        start=time.perf_counter()
        self.rows = tuple(v[:self.size].to(self.device) for v in tensors) if self.cached else None
        torch.cuda.synchronize(self.device)
        self.copy_seconds=time.perf_counter()-start
        self.bytes=needed if self.cached else 0

    def sample(self,batch):
        if not self.cached:
            return tuple(v.to(self.device) for v in self.buffer.sample(batch))
        ids=torch.randint(self.size,(min(batch,self.size),),device=self.index_device).to(self.device)
        return tuple(v.index_select(0,ids) for v in self.rows)
