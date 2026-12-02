"""One lossless compressed payload per parent/player half-pass.

The two arrays retain their exact fixed12 scale blocks, salts and integer
packing. Only compression/transport is shared. Old separate frames remain
readable, permitting conversion at a normal committed update boundary.
"""
import torch
from scripts.pbs_gpu_state import GPUStateCodec, state_arrays
from scripts.pbs_split_regrets import encode_split12,decode_split12,tr


class PairedState:
    def __init__(self,store):
        self.store=store
        source=store.codec
        if source.precision!='fixed12' or not source.split12:raise ValueError('Paired storage requires split12')
        self.codec=GPUStateCodec(source.algorithm,'f32',host_mode=source.host_mode)
        self.codec.pool=source.pool;self.codec.reuse_output=True
        self.buffer=None

    def layout(self,e,seat):
        names={f'reg{seat}','choice' if seat==e.tree.actor else 'response'}
        rows=[];at=0
        for name,z in state_arrays(e):
            if name not in names or not z.numel():continue
            n=z.numel();size=n+(n+1)//2;scale_count=(n+255)//256
            po=at;at+=(size+255)//256*256
            so=at;at+=(4*scale_count+255)//256*256
            rows.append((name,z,po,size,so,scale_count))
        if self.buffer is None or self.buffer.numel()<at:
            self.buffer=torch.empty((at+2**20-1)//2**20*2**20,device='cuda',dtype=torch.uint8)
        return self.buffer[:at],rows

    def save(self,key,e,seat,defer_sync):
        store=self.store;frames=store.frames.setdefault(key,{})
        data,rows=self.layout(e,seat)
        if not rows:return
        for name,z,po,size,so,count in rows:
            packed=data[po:po+size];scale=data[so:so+4*count].view(torch.float32)
            salt=291129+('reg0','reg1','choice','response').index(name)*131
            encode_split12[(tr.cdiv(z.numel(),256),)](z,packed,scale,e.counter,z.numel(),salt,256,enable_fp_fusion=False)
            if store.quantized_observer is not None and name.startswith('reg'):
                store.quantized_observer(key,name,z,packed,scale)
        name=f'pair{seat}';old=frames.get(name)
        self.codec.async_slots=store.codec.async_slots
        item=self.codec.save(data,name,e.counter,previous=old,defer_sync=defer_sync,
                             async_write=store.async_parents and defer_sync)
        total=store.bytes+item.bytes-(old.bytes if old else 0)
        # An old checkpoint can contain separate frames for either half.
        for field,*_ in rows:
            previous=frames.pop(field,None)
            if previous is not None:
                total-=previous.bytes
                if store.codec.pool:
                    store.codec.pool.release(previous.payload_slot);store.codec.pool.release(previous.scale_slot)
        if total>store.max_bytes:raise MemoryError('Paired state exceeded host guard')
        frames[name]=item;store.bytes=total
        if store.async_parents and self.codec.save_done is not None:done=self.codec.save_done
        else:done=torch.cuda.Event();done.record()
        store.ready_events[key]=done

    def load(self,key,e,slot):
        frames=self.store.frames[key]
        for seat in (0,1):
            field=f'pair{seat}'
            if field not in frames:
                names={f'reg{seat}','choice' if seat==e.tree.actor else 'response'}
                for name,z in state_arrays(e):
                    if name in names:self.store.codec.load(frames.get(name),z,name,slot['views'].get(name) if slot else None)
                continue
            data,rows=self.layout(e,seat)
            self.codec.load(frames[field],data,field,slot['views'].get(field) if slot else None)
            for name,z,po,size,so,count in rows:
                scale=data[so:so+4*count].view(torch.float32)
                decode_split12[(tr.cdiv(z.numel(),256),)](data[po:po+size],scale,z,z.numel(),256,enable_fp_fusion=False)
