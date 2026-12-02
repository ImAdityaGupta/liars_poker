"""GPU-compressed regret frames, stored in bounded host memory.

Quantization is optional and explicit. nvCOMP compression is lossless and uses
checksums. The float32 backend supplies a reference for integration tests.
"""
from dataclasses import dataclass
import torch
from nvidia import nvcomp
from scripts.pbs_regret_codec import ScaledHalf,ScaledFixed


@dataclass
class RegretFrame:
    payload: torch.Tensor
    scale: torch.Tensor | None
    numel: int
    shape: tuple
    precision: str
    payload_slot: object = None
    scale_slot: object = None
    raw12: bool = False
    split12: bool = False

    @property
    def bytes(self):
        return (self.payload_slot.size if self.payload_slot else self.payload.untyped_storage().nbytes())+(
            self.scale_slot.size if self.scale_slot else 0 if self.scale is None else self.scale.untyped_storage().nbytes())


class GPUStateCodec:
    def __init__(self,algorithm='LZ4',precision='f32',*,capacities=None,device='cuda',hands=None,host_mode='staged',split12=False,reuse_output=False,share_quant=False):
        if precision not in ('f32','nearest','stochastic','fixed10','fixed12','fixed14','fixed12b64','rowhalf'):raise ValueError(precision)
        self.algorithm,self.precision,self.device=algorithm,precision,device
        if host_mode not in ('pageable','staged','pinned','slab'):raise ValueError(host_mode)
        self.host_mode=host_mode
        if split12 and precision!='fixed12':raise ValueError('Split packing requires fixed12 integers')
        self.split12=split12;self.reuse_output=reuse_output;self.encode_output=None;self.encode_capacities={}
        self.share_quant=share_quant
        self.fused_pack=False
        self.fused_normalize=False
        self.save_stream=None;self.save_done=None
        self.async_slots=1;self.async_ring=[];self.async_next=0
        self.pool=None
        if host_mode=='slab':
            from scripts.pbs_pinned_pool import PinnedPool
            self.pool=PinnedPool()
        self.fixed=precision.startswith('fixed');self.block=64 if precision.endswith('b64') else 256
        self.bits=int(precision[5:].split('b')[0]) if self.fixed else None
        self.row=precision=='rowhalf';self.hands=hands
        if self.row and capacities is not None:
            if hands is None:raise ValueError('Row storage requires the private-hand count')
            self.block=hands
        self.codec=nvcomp.Codec(algorithm=algorithm,cuda_stream=torch.cuda.current_stream().cuda_stream,
                               checksum_policy=nvcomp.ChecksumPolicy.COMPUTE_AND_VERIFY)
        self.buffers={}
        self.host_stage=None
        self.load_stage=None;self.load_gpu=None
        self.configs={}
        self.packed_buffer=None
        self.f32_source=None;self.f32_output=None
        if capacities is not None and precision!='f32':
            if share_quant:capacities={'_shared':max(capacities.values())}
            for name,n in capacities.items():
                self.buffers[name]=(torch.empty(n,device=device,dtype=torch.int16 if self.fixed else torch.float16),
                                    torch.empty((n+self.block-1)//self.block,device=device,dtype=torch.float32))

    def half(self,z,name,need_q=True):
        # Do not keep a separate full-sized GPU buffer per public history.
        n=z.numel();key='_shared' if self.share_quant else name
        q,s=self.buffers.get(key,(None,None))
        if self.row:self.block=z.shape[-1]
        if need_q and (q is None or len(q)<n):
            q=torch.empty(n,device=z.device,dtype=torch.int16 if self.fixed else torch.float16)
        if s is None or len(s)<(n+self.block-1)//self.block:
            s=torch.empty((n+self.block-1)//self.block,device=z.device,dtype=torch.float32)
        self.buffers[key]=(q,s)
        if self.row:
            from scripts.pbs_row_codec import RowHalf
            item=object.__new__(RowHalf);item.h=self.block;item.rows=n//self.block
        else:item=object.__new__(ScaledFixed if self.fixed else ScaledHalf)
        item.q=q[:n] if q is not None else None;item.scale=s[:(n+self.block-1)//self.block]
        item.stochastic=self.precision=='stochastic';item.block=self.block;item.bits=self.bits
        item.salt=291129+('reg0','reg1','choice','response').index(name)*131
        return item

    def configuration(self,size):
        if size not in self.configs:
            c=self.codec.compression_config(size)
            self.configs[size]=(c,self.codec.decompression_config(c))
        return self.configs[size]

    @torch.no_grad()
    def save(self,z,name,counter,previous=None,*,raw12=False,defer_sync=False,async_write=False,observer=None):
        if z.numel()==0:return None
        scale=None;scale_slot=None;payload_slot=None
        async_path=async_write and self.reuse_output and not raw12 and self.host_mode in ('pinned','slab')
        async_slot=None
        if async_path and self.async_slots>1:
            if not self.async_ring:self.async_ring=[{} for _ in range(self.async_slots)]
            async_slot=self.async_ring[self.async_next];self.async_next=(self.async_next+1)%len(self.async_ring)
            self.encode_output=async_slot.get('buffer')
        shuffled=self.split12 and not raw12
        fused=self.fused_pack and shuffled
        if self.precision=='f32':
            source=z.reshape(-1)
            if source.data_ptr()%16:
                if self.f32_source is None or self.f32_source.numel()<source.numel():
                    self.f32_source=torch.empty_like(source)
                aligned=self.f32_source[:source.numel()];aligned.copy_(source);source=aligned
        else:
            half=self.half(z,name,need_q=not fused)
            if not fused:source,_=half.encode(z,counter)
        if shuffled:
            from scripts.pbs_split_regrets import split12,encode_split12,tr
            size=z.numel()+(z.numel()+1)//2
            if self.packed_buffer is None or self.packed_buffer.numel()<size:
                self.packed_buffer=torch.empty(size,device=z.device,dtype=torch.uint8)
            split= self.packed_buffer[:size]
            if fused:
                encode_split12[(tr.cdiv(z.numel(),256),)](z,split,half.scale,counter,z.numel(),half.salt,256,enable_fp_fusion=False)
            else:split12[(tr.cdiv((z.numel()+1)//2,256),)](source,split,z.numel(),256)
            source=split
        if observer is not None:
            if not shuffled:raise ValueError('Quantized path cache requires the split12 parent storage path')
            observer(source,half.scale)
        # Opt-in large-VRAM experiment: retain the very same split12 integers
        # on GPU, avoiding only lossless entropy coding and host DMA. The
        # quantizer and selected-path observer above still run unchanged.
        if previous is not None and getattr(previous,'uncompressed_split',False):
            if not shuffled or not previous.payload.is_cuda:
                raise ValueError('Resident split state requires GPU split12 storage')
            if previous.payload.numel()!=source.numel():
                raise ValueError('Resident split state shape changed')
            previous.payload.copy_(source);previous.scale.copy_(half.scale)
            return previous
        if raw12:
            if self.precision!='fixed12':raise ValueError('Raw packing requires the existing fixed12 quantizer')
            from scripts.pbs_packed_regrets import pack12,tr
            size=((z.numel()+1)//2)*3
            if self.packed_buffer is None or self.packed_buffer.numel()<size:
                self.packed_buffer=torch.empty(size,device=z.device,dtype=torch.uint8)
            gpu=self.packed_buffer[:size]
            pack12[(tr.cdiv((z.numel()+1)//2,256),)](source,gpu,z.numel(),256)
        else:
            config,_=self.configuration(source.numel()*source.element_size())
            wrapped=nvcomp.as_array(source,cuda_stream=torch.cuda.current_stream().cuda_stream)
            if self.reuse_output:
                previous_done=async_slot.get('done') if async_slot is not None else self.save_done
                if previous_done is not None:torch.cuda.current_stream().wait_event(previous_done)
                raw_size=source.numel()*source.element_size()
                if raw_size not in self.encode_capacities:
                    self.encode_capacities[raw_size]=self.codec.get_max_comp_buffer_size(wrapped)
                required=self.encode_capacities[raw_size]
                scale_offset=(required+255)//256*256
                capacity=scale_offset+(half.scale.numel()*4 if async_path and self.precision!='f32' else 0)
                if self.encode_output is None or self.encode_output.numel()<capacity:
                    self.encode_output=torch.empty((capacity+2**20-1)//2**20*2**20,device=z.device,dtype=torch.uint8)
                output=nvcomp.as_array(self.encode_output[:required],cuda_stream=torch.cuda.current_stream().cuda_stream)
            else:output=None
            packed=self.codec.encode(wrapped,out=output,compression_config=config)
            # Resolve used length before DLPack, avoiding worst-case extent.
            size=int(packed.buffer_size)
            gpu=self.encode_output[:size] if self.reuse_output else torch.from_dlpack(packed).view(torch.uint8).reshape(-1)[:size]
        # Optional benchmark-only residency: a frame explicitly migrated to
        # GPU stays there. Compression and quantization remain identical;
        # only its destination changes. Normal host frames take the old path.
        if previous is not None and previous.payload.is_cuda:
            if self.precision!='f32':
                scale=previous.scale if previous.scale is not None and previous.scale.shape==half.scale.shape else torch.empty_like(half.scale)
                scale.copy_(half.scale)
            capacity=previous.payload.untyped_storage().nbytes()
            payload=previous.payload.as_strided((size,),(1,)) if capacity>=size else torch.empty(size,device=z.device,dtype=torch.uint8)
            payload.copy_(gpu)
            return RegretFrame(payload,scale,z.numel(),tuple(z.shape),self.precision,raw12=raw12,split12=shuffled)
        # Allocate host metadata only after compression succeeds. A transient
        # nvCOMP allocation failure must not leave an untracked pinned slot.
        if self.precision!='f32':
            if previous is not None and previous.scale is not None and previous.scale.shape==half.scale.shape:
                scale=previous.scale;scale_slot=previous.scale_slot
            elif self.pool:scale,scale_slot=self.pool.allocate(half.scale.numel(),torch.float32)
            else:scale=torch.empty_like(half.scale,device='cpu',pin_memory=self.host_mode=='pinned')
            if not async_path:scale.copy_(half.scale,non_blocking=scale.is_pinned())
        # Direct GPU->new pageable allocation incurs serial first-touch page
        # faults (~1 GB/s measured). DMA into one reusable pinned buffer, then
        # copy to host with the explicitly tuned PyTorch CPU thread count.
        capacity=(previous.payload_slot.size if previous.payload_slot else previous.payload.untyped_storage().nbytes()) if previous is not None else 0
        if capacity>=size:
            payload=previous.payload.as_strided((size,),(1,));payload_slot=previous.payload_slot
        elif self.pool:
            try:payload,payload_slot=self.pool.allocate(size)
            except MemoryError:
                if previous is None or scale_slot is not previous.scale_slot:self.pool.release(scale_slot)
                raise
        else:
            granularity=2**16 if size<8*2**20 else 2**20
            capacity=((size+granularity-1)//granularity)*granularity
            payload=torch.empty(capacity,dtype=torch.uint8,pin_memory=self.host_mode=='pinned')[:size]
        if payload.is_pinned():
            if async_path:
                if self.save_stream is None:self.save_stream=torch.cuda.Stream()
                gpu_scale=None
                if self.precision!='f32':
                    gpu_scale=self.encode_output[scale_offset:scale_offset+half.scale.numel()*4].view(torch.float32)
                    gpu_scale.copy_(half.scale)
                ready=torch.cuda.Event();ready.record()
                self.encode_output.record_stream(self.save_stream)
                with torch.cuda.stream(self.save_stream):
                    self.save_stream.wait_event(ready)
                    payload.copy_(gpu,non_blocking=True)
                    if gpu_scale is not None:scale.copy_(gpu_scale,non_blocking=True)
                    done=torch.cuda.Event();done.record()
                self.save_done=done
                if async_slot is not None:async_slot.update(buffer=self.encode_output,done=done)
                if not defer_sync:done.synchronize()
            else:
                payload.copy_(gpu,non_blocking=True)
                if not defer_sync:torch.cuda.current_stream().synchronize()
        else:
            if self.host_stage is None or self.host_stage.numel()<size:
                capacity=1<<(max(size,2**20)-1).bit_length()
                self.host_stage=torch.empty(capacity,dtype=torch.uint8,pin_memory=True)
            stage=self.host_stage[:size];stage.copy_(gpu,non_blocking=True)
            torch.cuda.current_stream().synchronize();payload.copy_(stage)
        assert payload.numel()==size
        if self.pool and payload_slot is not None:self.pool.trim(payload_slot,size)
        if self.pool and previous is not None:
            if previous.payload_slot is not payload_slot:self.pool.release(previous.payload_slot)
            if previous.scale_slot is not scale_slot:self.pool.release(previous.scale_slot)
        return RegretFrame(payload,scale,z.numel(),tuple(z.shape),self.precision,payload_slot,scale_slot,raw12,shuffled)

    @torch.no_grad()
    def load(self,frame,z,name,prepared=None,normalize=None):
        if frame is None:
            z.zero_();return
        if frame.numel!=z.numel() or frame.shape!=tuple(z.shape) or frame.precision!=self.precision:
            raise ValueError('State frame does not match solver layout/precision')
        if prepared is None and frame.payload.is_cuda:
            prepared=dict(payload=frame.payload,scale=frame.scale)
        decoded=(frame.payload if getattr(frame,'uncompressed_split',False)
                 else prepared.get('decoded') if prepared is not None else None)
        size=frame.payload.numel()
        if prepared is not None:packed=prepared['payload']
        elif self.host_mode=='pageable':packed=frame.payload.to(z.device)
        else:
            if self.load_gpu is None or self.load_gpu.numel()<size:
                capacity=1<<(max(size,2**20)-1).bit_length()
                self.load_gpu=torch.empty(capacity,device=z.device,dtype=torch.uint8)
            packed=self.load_gpu[:size]
            if frame.payload.is_pinned():packed.copy_(frame.payload,non_blocking=True)
            else:
                if self.load_stage is None or self.load_stage.numel()<size:
                    capacity=1<<(max(size,2**20)-1).bit_length()
                    self.load_stage=torch.empty(capacity,dtype=torch.uint8,pin_memory=True)
                stage=self.load_stage[:size];stage.copy_(frame.payload)
                packed.copy_(stage,non_blocking=True)
                # The CPU staging buffer may be reused by the next load.
                torch.cuda.current_stream().synchronize()
        destination=None
        if self.precision=='f32':
            out=z.reshape(-1).view(torch.uint8)
            if out.data_ptr()%16:
                destination=out
                if self.f32_output is None or self.f32_output.numel()<out.numel():
                    self.f32_output=torch.empty_like(out)
                out=self.f32_output[:out.numel()]
        else:
            half=self.half(z,name,need_q=not (frame.raw12 or getattr(frame,'split12',False)))
            half.scale.copy_(prepared['scale'] if prepared is not None else frame.scale,
                             non_blocking=prepared is not None or frame.scale.is_pinned())
            if frame.raw12:
                from scripts.pbs_packed_regrets import decode12,tr
                decode12[(tr.cdiv(z.numel(),256),)](packed,half.scale,z,z.numel(),256,enable_fp_fusion=False)
                return
            if getattr(frame,'split12',False):
                size=z.numel()+(z.numel()+1)//2
                if decoded is not None:out=decoded
                elif self.packed_buffer is None or self.packed_buffer.numel()<size:
                    self.packed_buffer=torch.empty(size,device=z.device,dtype=torch.uint8)
                if decoded is None:out=self.packed_buffer[:size]
            else:out=half.q.view(torch.uint8)
        if decoded is None:
            _,config=self.configuration(out.numel()*out.element_size())
            self.codec.decode(nvcomp.as_array(packed),out=nvcomp.as_array(out),decompression_config=config)
        if destination is not None:destination.copy_(out)
        if getattr(frame,'split12',False):
            from scripts.pbs_split_regrets import decode_split12,tr
            if normalize is not None and self.fused_normalize:
                from scripts.pbs_split_regrets import decode_normalize12
                engine,seat=normalize;tile=getattr(engine,'normalize_tile',128)
                for starts,degrees,width in engine.norm_groups[seat]:
                    decode_normalize12[(len(starts),len(z),tr.cdiv(z.shape[-1],tile))](
                        out,half.scale,z,engine.p[seat],starts,degrees,z.shape[1],z.shape[2],z.numel(),width,tile,
                        enable_fp_fusion=False)
                return True
            decode_split12[(tr.cdiv(z.numel(),256),)](out,half.scale,z,z.numel(),256,enable_fp_fusion=False)
        elif self.precision!='f32':half.decode(z)


def state_arrays(e):return [('reg0',e.reg[0]),('reg1',e.reg[1]),('choice',e.choice_reg),('response',e.response_reg)]


class RegretStore:
    def __init__(self,codec,max_bytes=130*1024**3,*,raw_children=False,raw_limit=1048576):
        self.codec,self.max_bytes=codec,max_bytes
        self.frames={};self.bytes=0;self.prefetcher=None
        self.ready_events={}
        self.raw_children=raw_children
        self.raw_limit=raw_limit
        self.async_parents=False
        self.quantized_observer=None
        self.pair_backend=None
        self.checkpoint=None

    def wait_checkpoint(self,keys):
        if self.checkpoint is not None:
            for key in keys:self.checkpoint.wait_key(key)

    def enable_prefetch(self):
        from scripts.pbs_state_prefetch import StatePrefetch
        self.prefetcher=StatePrefetch(algorithm=self.codec.algorithm)

    def prefetch(self,key):
        if self.prefetcher is not None:self.prefetcher.schedule(key,self.frames.get(key,{}),self.ready_events.get(key))

    def adopt(self,key,frames):
        """Move replayed child frames into this store's normal pinned storage."""
        if key in self.frames:raise ValueError('Duplicate adopted state')
        target={};pool=self.codec.pool;slots=[]
        try:
            for name,frame in frames.items():
                if frame is None:target[name]=None;continue
                if pool is None:target[name]=frame;continue
                payload,ps=pool.allocate(frame.payload.numel(),frame.payload.dtype);slots.append(ps)
                payload.copy_(frame.payload);scale=ss=None
                if frame.scale is not None:
                    scale,ss=pool.allocate(frame.scale.numel(),frame.scale.dtype);slots.append(ss)
                    scale.copy_(frame.scale)
                target[name]=RegretFrame(payload,scale,frame.numel,frame.shape,frame.precision,ps,ss,frame.raw12,getattr(frame,'split12',False))
            total=self.bytes+sum(v.bytes for v in target.values() if v is not None)
            if total>self.max_bytes:raise MemoryError('Adopted state exceeds host guard')
        except Exception:
            for slot in slots:pool.release(slot)
            raise
        self.frames[key]=target;self.bytes=total

    def load(self,key,e):
        frame=self.frames.get(key,{})
        slot=self.prefetcher.acquire(key) if self.prefetcher is not None else None
        if slot is None and key in self.ready_events:torch.cuda.current_stream().wait_event(self.ready_events[key])
        if 'pair0' in frame or 'pair1' in frame:
            if self.pair_backend is None:
                from scripts.pbs_paired_state import PairedState
                self.pair_backend=PairedState(self)
            self.pair_backend.load(key,e,slot)
            if slot is not None:self.prefetcher.release(slot)
            for seat in (0,1):e.normalize(e.reg[seat],seat,out=e.p[seat])
            return
        normalized=set()
        for name,z in state_arrays(e):
            norm=(e,int(name[-1])) if name.startswith('reg') and hasattr(e,'norm_groups') else None
            done=self.codec.load(frame.get(name),z,name,slot['views'].get(name) if slot is not None else None,normalize=norm)
            if done and norm is not None:normalized.add(norm[1])
        if slot is not None:self.prefetcher.release(slot)
        for seat in (0,1):
            if seat not in normalized:e.normalize(e.reg[seat],seat,out=e.p[seat])

    def load_view(self,key,view):
        frames=self.frames.get(key,{})
        for name,z in state_arrays(view):self.codec.load(frames.get(name),z,name)

    def save_half(self,key,e,seat,*,defer_sync=False):
        self.wait_checkpoint((key,))
        if self.pair_backend is not None and isinstance(key,int):
            try:return self.pair_backend.save(key,e,seat,defer_sync)
            except MemoryError:
                if self.codec.pool is None:raise
                self.codec.pool.compact(v for row in self.frames.values() for v in row.values())
            return self.pair_backend.save(key,e,seat,defer_sync)
        frame=self.frames.setdefault(key,{})
        names={f'reg{seat}','choice' if seat==e.tree.actor else 'response'}
        for name,z in state_arrays(e):
            if name not in names:continue
            old=frame.get(name)
            old_bytes=old.bytes if old else 0
            # Tiny child arrays are dominated by compression/export overhead.
            # Pack their existing integers directly; large arrays retain ANS.
            raw12=(self.raw_children and isinstance(key,tuple) and key[0]=='child'
                   and self.codec.precision=='fixed12' and z.numel()<=self.raw_limit
                   and self.bytes+z.numel()*1.52-old_bytes<self.max_bytes-4*2**30)
            retry=False
            async_write=self.async_parents and isinstance(key,int) and defer_sync
            observer=(lambda packed,scale:self.quantized_observer(key,name,z,packed,scale)) if self.quantized_observer is not None and isinstance(key,int) and name.startswith('reg') else None
            try:item=self.codec.save(z,name,e.counter,previous=old,raw12=raw12,defer_sync=defer_sync,async_write=async_write,observer=observer)
            except (MemoryError,RuntimeError) as exc:
                import time
                from scripts.pbs_six_common import event
                if isinstance(exc,MemoryError):
                    if not self.codec.pool:raise
                    start=time.perf_counter()
                    self.codec.pool.compact(v for row in self.frames.values() for v in row.values())
                    event(stage='pinned_pool_compact',seconds=time.perf_counter()-start,
                          used_gib=self.codec.pool.used/2**30,reserved_gib=self.codec.pool.reserved/2**30)
                elif 'out of memory' in str(exc).lower():
                    # nvCOMP allocates outside PyTorch's caching allocator.
                    # Free cached, unused PyTorch blocks before one retry.
                    event(stage='nvcomp_workspace_retry',array=name,
                          allocated_gib=torch.cuda.memory_allocated()/2**30,
                          reserved_gib=torch.cuda.memory_reserved()/2**30)
                else:raise
                retry=True
            # Leave the except block before retrying. Otherwise its traceback
            # keeps the failed encode's large CUDA buffers alive, doubling the
            # transient compression workspace exactly at a capacity boundary.
            if retry:
                import gc
                gc.collect();torch.cuda.empty_cache()
                item=self.codec.save(z,name,e.counter,previous=old,raw12=raw12,defer_sync=defer_sync,async_write=async_write,observer=observer)
            new_bytes=self.bytes+(item.bytes if item else 0)-old_bytes
            if new_bytes>self.max_bytes:
                raise MemoryError(f'Compressed state would exceed {self.max_bytes/2**30:.1f} GiB; no new run launched')
            frame[name]=item;self.bytes=new_bytes
        if defer_sync and isinstance(key,int):
            if self.async_parents and self.codec.save_done is not None:self.ready_events[key]=self.codec.save_done
            else:
                done=torch.cuda.Event();done.record();self.ready_events[key]=done


class AverageStore:
    """Lossless temporary child averages during one parent replay/export."""
    def __init__(self,algorithm='ANS',max_bytes=96*2**30):
        self.codec=GPUStateCodec(algorithm,'f32');self.max_bytes=max_bytes;self.frames={};self.bytes=0

    def arrays(self,e):return [('reg0',e.sums[0]),('reg1',e.sums[1]),('choice',e.choice_sum),('response',e.response_sum)]

    def load(self,key,e):
        frame=self.frames.get(key,{})
        for name,z in self.arrays(e):self.codec.load(frame.get(name),z,name)

    def save(self,key,e):
        frame=self.frames.setdefault(key,{})
        for name,z in self.arrays(e):
            old=frame.get(name);old_bytes=old.bytes if old else 0
            new=self.codec.save(z,name,e.counter,previous=old)
            total=self.bytes+(new.bytes if new else 0)-old_bytes
            if total>self.max_bytes:raise MemoryError('Temporary replay averages exceeded their memory budget')
            frame[name]=new;self.bytes=total
