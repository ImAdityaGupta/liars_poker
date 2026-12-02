"""Exact packed parent residency: skip ANS, preserve fixed12 quantization."""
import torch
from nvidia import nvcomp
from scripts.pbs_gpu_state import RegretFrame


@torch.no_grad()
def migrate_split(store,budget,headroom=12*2**30):
    if store.codec.precision!='fixed12' or not store.codec.split12:
        raise ValueError('Split12 codec required')
    torch.cuda.synchronize()
    if store.prefetcher:store.prefetcher.clear()
    used=parents=old_bytes=0
    # Prefer parents with the smallest expansion from compressed to packed.
    candidates=[]
    for key,frames in store.frames.items():
        if not isinstance(key,int):continue
        fs=[f for f in frames.values() if f is not None]
        if not fs or any(f.payload.is_cuda or not f.split12 for f in fs):continue
        packed=sum(f.numel+(f.numel+1)//2+f.scale.numel()*4 for f in fs)
        compressed=sum(f.bytes for f in fs)
        candidates.append((packed/max(1,compressed),key,packed))
    for _,key,needed in sorted(candidates):
        if used+needed>budget:continue
        if torch.cuda.mem_get_info()[0]<needed+headroom:continue
        frames=store.frames[key]
        for name,f in list(frames.items()):
            if f is None:continue
            n=f.numel+(f.numel+1)//2
            payload=torch.empty(n,device='cuda',dtype=torch.uint8)
            incoming=f.payload.to('cuda');_,config=store.codec.configuration(n)
            store.codec.codec.decode(nvcomp.as_array(incoming),out=nvcomp.as_array(payload),decompression_config=config)
            scale=f.scale.to('cuda');torch.cuda.synchronize();del incoming
            g=RegretFrame(payload,scale,f.numel,f.shape,f.precision,split12=True)
            g.uncompressed_split=True
            before=f.bytes;frames[name]=g;store.bytes+=g.bytes-before;old_bytes+=before
            if store.codec.pool:
                store.codec.pool.release(f.payload_slot);store.codec.pool.release(f.scale_slot)
        parents+=1;used+=needed
    store.max_bytes=max(store.max_bytes,store.bytes+4*2**30)
    return dict(packed_gib=used/2**30,compressed_gib=old_bytes/2**30,parents=parents)


@torch.no_grad()
def demigrate_split(store):
    torch.cuda.synchronize()
    for frames in store.frames.values():
        for name,f in list(frames.items()):
            if f is None or not getattr(f,'uncompressed_split',False):continue
            config,_=store.codec.configuration(f.payload.numel())
            encoded=store.codec.codec.encode(nvcomp.as_array(f.payload),compression_config=config)
            n=int(encoded.buffer_size);gpu=torch.from_dlpack(encoded).view(torch.uint8).reshape(-1)[:n]
            payload,ps=store.codec.pool.allocate(n,torch.uint8)
            scale,ss=store.codec.pool.allocate(f.scale.numel(),f.scale.dtype)
            payload.copy_(gpu,non_blocking=True);scale.copy_(f.scale,non_blocking=True)
            torch.cuda.synchronize()
            g=RegretFrame(payload,scale,f.numel,f.shape,f.precision,ps,ss,split12=True)
            frames[name]=g;store.bytes+=g.bytes-f.bytes
    torch.cuda.empty_cache()
