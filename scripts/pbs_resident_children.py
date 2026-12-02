"""Bounded per-partition replay state; avoid repeated host trips when it fits.

The same per-group storage quantizer is applied after every half pass. This
changes placement only. Large/concentrated partitions retain the host backend.
"""
import torch
from scripts.pbs_gpu_state import RegretStore,state_arrays


class ResidentChildren(RegretStore):
    def __init__(self,codec,max_bytes):
        super().__init__(codec,max_bytes);self.counters={}

    def load_view(self,key,view):
        frames=self.frames.get(key,{})
        for name,z in state_arrays(view):
            if name in frames:z.copy_(frames[name])
            else:z.zero_()

    def load(self,key,e):
        self.load_view(key,e)
        for s in (0,1):e.normalize(e.reg[s],s,out=e.p[s])

    def save_half(self,key,e,seat,*,defer_sync=False):
        frames=self.frames.setdefault(key,{})
        names={f'reg{seat}','choice' if seat==e.tree.actor else 'response'}
        for name,z in state_arrays(e):
            if name not in names:continue
            if name not in frames:
                size=z.numel()*z.element_size()
                if self.bytes+size>self.max_bytes:raise MemoryError('Resident replay child guard')
                frames[name]=torch.empty_like(z);self.bytes+=size
            dest=frames[name];dest.copy_(z)
            if self.codec.precision!='f32' and dest.numel():self.codec.half(dest,name).roundtrip(dest,e.counter)
        if key not in self.counters:self.counters[key]=e.counter.clone()
        else:self.counters[key].copy_(e.counter)

    def export_frames(self):
        for key,frames in self.frames.items():
            yield key,{name:self.codec.save(z,name,self.counters[key]) for name,z in frames.items()}


class ResidentAverages:
    def __init__(self,max_bytes):self.frames={};self.bytes=0;self.max_bytes=max_bytes
    def arrays(self,e):return [('reg0',e.sums[0]),('reg1',e.sums[1]),('choice',e.choice_sum),('response',e.response_sum)]
    def load(self,key,e):
        frames=self.frames.get(key,{})
        for name,z in self.arrays(e):
            if name in frames:z.copy_(frames[name])
            else:z.zero_()
    def save(self,key,e):
        frames=self.frames.setdefault(key,{})
        for name,z in self.arrays(e):
            if name not in frames:
                size=z.numel()*z.element_size()
                if self.bytes+size>self.max_bytes:raise MemoryError('Resident replay average guard')
                frames[name]=torch.empty_like(z);self.bytes+=size
            frames[name].copy_(z)
