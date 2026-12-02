"""Keep replay child state in its exact existing fixed12 encoding on GPU.

This uses about 38% of float32-resident state, allowing large partitions to
avoid per-update nvCOMP and host transfers. Rounding groups/counters and the
decoded values are unchanged; compression is performed only at final export.
"""
import torch
import triton as tr
from scripts.pbs_resident_children import ResidentChildren
from scripts.pbs_gpu_state import state_arrays
from scripts.pbs_split_regrets import encode_split12,decode_split12


class PackedResidentChildren(ResidentChildren):
    def __init__(self,codec,max_bytes):
        super().__init__(codec,max_bytes)
        if codec.precision!='fixed12':raise ValueError('Exact fixed12 state required')

    def load_view(self,key,view):
        frames=self.frames.get(key,{})
        for name,z in state_arrays(view):
            frame=frames.get(name)
            if frame is None:z.zero_()
            elif z.numel():
                payload,scale,shape=frame
                decode_split12[(tr.cdiv(z.numel(),256),)](payload,scale,z,z.numel(),256,enable_fp_fusion=False)

    def save_half(self,key,e,seat,*,defer_sync=False):
        frames=self.frames.setdefault(key,{})
        names={f'reg{seat}','choice' if seat==e.tree.actor else 'response'}
        for name,z in state_arrays(e):
            if name not in names:continue
            n=z.numel();size=n+(n+1)//2;blocks=tr.cdiv(n,256)
            if name not in frames:
                needed=size+blocks*4
                if self.bytes+needed>self.max_bytes:raise MemoryError('Packed resident replay guard')
                frames[name]=(torch.empty(size,device=z.device,dtype=torch.uint8),
                              torch.empty(blocks,device=z.device),tuple(z.shape))
                self.bytes+=needed
            payload,scale,_=frames[name]
            if n:
                salt=291129+('reg0','reg1','choice','response').index(name)*131
                encode_split12[(blocks,)](z,payload,scale,e.counter,n,salt,256,enable_fp_fusion=False)
        if key not in self.counters:self.counters[key]=e.counter.clone()
        else:self.counters[key].copy_(e.counter)

    def export_frames(self):
        scratch=None
        for key,frames in self.frames.items():
            out={}
            for name,(payload,scale,shape) in frames.items():
                n=1
                for dim in shape:n*=dim
                if scratch is None or scratch.numel()<n:scratch=torch.empty(n,device=payload.device)
                z=scratch[:n].view(shape)
                if n:decode_split12[(tr.cdiv(n,256),)](payload,scale,z,n,256,enable_fp_fusion=False)
                out[name]=self.codec.save(z,name,self.counters[key])
            yield key,out
