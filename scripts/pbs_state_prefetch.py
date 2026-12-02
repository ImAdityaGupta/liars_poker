"""Bounded DMA of pinned compressed frames, without speculative solves."""
import torch


class StatePrefetch:
    def __init__(self,slots=1,algorithm='ANS'):
        self.stream=torch.cuda.Stream();self.slots=[{} for _ in range(slots)];self.next=0;self.pending={}
        self.predecode=False;self.decoder=None;self.decode_configs={};self.algorithm=algorithm

    def _reserve(self,slot,name,size):
        if slot.get(name) is not None and slot[name].numel()>=size:return
        # release() recorded the last consumer on the default stream, and
        # schedule() queued that event above. Wait before dropping aliases.
        self.stream.synchronize()
        # Assignment evaluates torch.empty before discarding the previous
        # buffer. The views also retain it. That transient double allocation
        # caused production OOM when compressed frames grew after update432.
        slot.pop('views',None)
        slot.pop(name,None)
        capacity=(size+2**20-1)//2**20*2**20
        try:slot[name]=torch.empty(capacity,device='cuda',dtype=torch.uint8)
        except torch.OutOfMemoryError:
            # Free retired cached blocks before one retry. Do not suppress a
            # genuinely insufficient working set or change the solver state.
            torch.cuda.empty_cache()
            slot[name]=torch.empty(capacity,device='cuda',dtype=torch.uint8)
        self.stream.wait_stream(torch.cuda.current_stream())
        slot[name].record_stream(self.stream)

    def schedule(self,key,frames,ready=None):
        if key in self.pending or not frames:return
        if any(not z.payload.is_pinned() or (z.scale is not None and not z.scale.is_pinned())
               for z in frames.values() if z is not None):return
        layout=[];size=0
        for name,frame in frames.items():
            if frame is None:continue
            for field in ('payload','scale'):
                z=getattr(frame,field)
                if z is None:continue
                size=(size+255)//256*256
                layout.append((name,field,z,size));size+=z.numel()*z.element_size()
        if not size:return
        decoded_size=0;decoded_layout=[]
        if self.predecode:
            # The largest array supplies most of the decompression benefit;
            # one extra buffer leaves room for nvCOMP's transient workspace.
            largest=max((f.numel for f in frames.values() if f is not None and getattr(f,'split12',False)),default=0)
            chosen=False
            for name,frame in frames.items():
                if frame is not None and getattr(frame,'split12',False) and frame.numel==largest and not chosen:
                    chosen=True
                    decoded_size=(decoded_size+255)//256*256
                    n=frame.numel+(frame.numel+1)//2
                    decoded_layout.append((name,decoded_size,n));decoded_size+=n
        slot=self.slots[self.next];self.next=(self.next+1)%len(self.slots)
        if slot.get('key') in self.pending:
            raise RuntimeError('Prefetch buffer reused before its frame was consumed')
        if 'done' in slot:self.stream.wait_event(slot['done'])
        if ready is not None:self.stream.wait_event(ready)
        # Capacity changes are rare; wait before replacing an in-flight buffer.
        if slot.get('buffer') is None or slot['buffer'].numel()<size:
            self._reserve(slot,'buffer',size)
        if decoded_size and (slot.get('decoded') is None or slot['decoded'].numel()<decoded_size):
            self._reserve(slot,'decoded',decoded_size)
        views={}
        with torch.cuda.stream(self.stream):
            for name,field,z,offset in layout:
                gpu=slot['buffer'][offset:offset+z.numel()*z.element_size()].view(z.dtype).view(z.shape)
                gpu.copy_(z,non_blocking=True);views.setdefault(name,{})[field]=gpu
            if decoded_layout:
                from nvidia import nvcomp
                if self.decoder is None:
                    self.decoder=nvcomp.Codec(algorithm=self.algorithm,cuda_stream=self.stream.cuda_stream,
                        checksum_policy=nvcomp.ChecksumPolicy.COMPUTE_AND_VERIFY)
                for name,offset,n in decoded_layout:
                    if n not in self.decode_configs:
                        self.decode_configs[n]=self.decoder.decompression_config(self.decoder.compression_config(n))
                    out=slot['decoded'][offset:offset+n]
                    self.decoder.decode(nvcomp.as_array(views[name]['payload'],cuda_stream=self.stream.cuda_stream),
                        out=nvcomp.as_array(out,cuda_stream=self.stream.cuda_stream),decompression_config=self.decode_configs[n])
                    views[name]['decoded']=out
            ready=torch.cuda.Event();ready.record()
        slot.update(key=key,views=views,ready=ready)
        self.pending[key]=slot

    def acquire(self,key):
        slot=self.pending.pop(key,None)
        if slot is None:return None
        torch.cuda.current_stream().wait_event(slot['ready'])
        return slot

    def release(self,slot):
        if slot is None:return
        done=torch.cuda.Event();done.record();slot['done']=done

    def clear(self):
        torch.cuda.synchronize();self.pending.clear();self.slots=[{} for _ in self.slots];self.next=0
        self.decoder=None;self.decode_configs.clear()
