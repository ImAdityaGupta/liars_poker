"""Coalesced raw fixed12 child storage, retaining original quantizer groups.

Every frame remains readable by RegretStore. A parent page owns no extra host
state: its subslots replace the original raw frames in the same pinned pool.
One H2D transfer feeds all child bundles; two name ranges return the updated
seat. The ragged kernels restart scale blocks and random indices per original
group, exactly as the old per-group codec does.
"""
from dataclasses import dataclass
import numpy as np
import torch
import triton as tr
import triton.language as tl
from scripts.pbs_gpu_state import RegretFrame,state_arrays
from scripts.pbs_pinned_pool import Slot


@tr.jit
def _decode_page(Page,Meta,Groups,Blocks,Z,B:tl.constexpr):
    b=tl.program_id(0);g=tl.load(Groups+b);block=tl.load(Blocks+b)
    start=tl.load(Meta+g*4);n=tl.load(Meta+g*4+1)
    po=tl.load(Meta+g*4+2);so=tl.load(Meta+g*4+3)
    i=block*B+tl.arange(0,B);ok=i<n;pair=i//2
    value=tl.full((B,),0,tl.uint32)
    for byte in tl.static_range(3):
        value|=tl.load(Page+po+pair*3+byte,ok,0).to(tl.uint32)<<(8*byte)
    q=((value>>((i%2)*12))&4095).to(tl.float32)
    scales=(Page+so).to(tl.pointer_type(tl.float32))
    scale=tl.load(scales+block)
    result=tl.div_rn(q,tl.full((),4095,tl.float32))*scale
    tl.store(Z+start+i,tl.where(q==4095,scale,result),ok)


@tr.jit
def _encode_page(Z,Page,Meta,Groups,Blocks,Counter,SALT:tl.constexpr,B:tl.constexpr):
    b=tl.program_id(0);g=tl.load(Groups+b);block=tl.load(Blocks+b)
    start=tl.load(Meta+g*4);n=tl.load(Meta+g*4+1)
    po=tl.load(Meta+g*4+2);so=tl.load(Meta+g*4+3)
    i=block*B+tl.arange(0,B);x=tl.load(Z+start+i,i<n,0.)
    scale=tl.maximum(tl.max(tl.abs(x)),1e-30)
    z=x/scale*4095;lower=tl.floor(z);fraction=z-lower
    step=tl.load(Counter).to(tl.uint32);random=tl.rand(step*747796405+SALT,i)
    nearest=tl.floor(z+.5)
    on_grid=tl.abs(z-nearest)<=4.*1.1920928955078125e-7*tl.maximum(tl.abs(z),1.)
    q=tl.where(on_grid,nearest,lower+tl.where(random<fraction,1.,0.))
    q=tl.minimum(tl.maximum(q,0.),4095).to(tl.uint32)
    qq=tl.reshape(q,(B//2,2));col=tl.arange(0,2)
    even=tl.sum(tl.where(col[None,:]==0,qq,0),1)
    odd=tl.sum(tl.where(col[None,:]==1,qq,0),1)
    pairs=block*(B//2)+tl.arange(0,B//2);value=even|(odd<<12)
    for byte in tl.static_range(3):
        tl.store(Page+po+pairs*3+byte,((value>>(8*byte))&255).to(tl.uint8),pairs<(n+1)//2)
    scales=(Page+so).to(tl.pointer_type(tl.float32));tl.store(scales+block,scale)


@dataclass
class Page:
    keys:tuple
    generation:int
    host:torch.Tensor
    ranges:dict
    offsets:dict
    metadata:dict


class ChildPages:
    def __init__(self,store):
        self.store=store;self.pages={};self.gpu=None;self.active=None
        self.hits=0;self.fallbacks=0;self.rebuilds=0
        self.graphs={};self.graph_ready={};self.iteration_tensor=torch.zeros((),device='cuda')

    def _build(self,parent,groups):
        store=self.store;pool=store.codec.pool;keys=tuple(g['key'] for g in groups)
        if pool is None or store.codec.precision!='fixed12':return None
        frames=[];offsets={};ranges={};size=0
        for name in ('reg0','reg1','choice','response'):
            begin=size
            for key in keys:
                row=store.frames.get(key)
                if row is None or name not in row:return None
                frame=row[name]
                if frame is None:continue
                if not frame.raw12 or frame.payload_slot is None or frame.scale_slot is None:return None
                po=size;size+=(frame.payload.numel()+255)//256*256
                so=size;size+=(frame.scale.numel()*4+255)//256*256
                offsets[key,name]=(po,so)
                frames.append((key,name,frame,po,so))
            ranges[name]=(begin,size)
        if not size:return None
        # At most one parent's transient duplicate page, never a second store.
        # Fallback is the existing bounded implementation if no room remains.
        torch.cuda.current_stream().synchronize()
        try:host,slot=pool.allocate(size)
        except MemoryError:return None
        replacements=[]
        try:
            for key,name,old,po,so in frames:
                payload=host[po:po+old.payload.numel()]
                scale=host[so:so+old.scale.numel()*4].view(torch.float32)
                payload.copy_(old.payload);scale.copy_(old.scale)
                ps=Slot(slot.block,slot.offset+po,(old.payload.numel()+255)//256*256)
                ss=Slot(slot.block,slot.offset+so,(old.scale.numel()*4+255)//256*256)
                new=RegretFrame(payload,scale,old.numel,old.shape,old.precision,ps,ss,True,False)
                replacements.append((key,name,old,new))
        except BaseException:
            pool.release(slot);raise
        # The page's allocation is now represented by disjoint frame subslots.
        # Existing compaction, export and fallback decoding still see every byte.
        for key,name,old,new in replacements:
            store.frames[key][name]=new;store.bytes+=new.bytes-old.bytes
            pool.release(old.payload_slot);pool.release(old.scale_slot)
        self.rebuilds+=1
        return Page(keys,getattr(pool,'generation',0),host,ranges,offsets,{})

    @torch.no_grad()
    def begin(self,parent,groups):
        page=self.pages.get(parent);keys=tuple(g['key'] for g in groups)
        # _build may relocate/free old host frames; finish overwrites them.
        self.store.wait_checkpoint(keys)
        generation=getattr(self.store.codec.pool,'generation',0)
        if page is None or page.keys!=keys or page.generation!=generation:
            page=self._build(parent,groups)
            if page is None:self.fallbacks+=1;return False
            self.pages[parent]=page
        n=page.host.numel()
        if self.gpu is None or self.gpu.numel()<n:
            self.graphs.clear();self.graph_ready.clear()
            self.gpu=torch.empty((n+2**20-1)//2**20*2**20,device='cuda',dtype=torch.uint8)
        self.gpu[:n].copy_(page.host,non_blocking=True);self.active=page;self.hits+=1
        return True

    def execute_graph(self,parent,seat,iteration,incoming,priors,values,pool,operation):
        self.iteration_tensor.fill_(iteration)
        key=(parent,seat)
        signature=(id(self.active),self.gpu.data_ptr(),tuple(z.data_ptr() for z in incoming),
                   tuple(z.data_ptr() for z in priors),values.data_ptr())
        cached=self.graphs.get(key)
        if cached is None or cached[0]!=signature:
            if self.graph_ready.get(key)!=signature:
                operation(self.iteration_tensor)
                self.graph_ready[key]=signature
                return
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,pool=pool):operation(self.iteration_tensor)
            self.graphs[key]=(signature,graph)
        self.graphs[key][1].replay()

    def _metadata(self,groups,engine,name):
        page=self.active;key=(tuple(g['key'] for g in groups),name)
        cached=page.metadata.get(key)
        if cached is not None:return cached
        arrays=dict(state_arrays(engine));per_row=arrays[name].numel()//engine.batch
        rows=[];offset=0;counts=[]
        for group in groups:
            n=per_row*group['batch']
            if n:
                po,so=page.offsets[group['key'],name]
                rows.append((offset,n,po,so));counts.append((n+255)//256)
            offset+=n
        if not rows:return None
        count=np.array(counts,np.int64)
        gids=np.repeat(np.arange(len(rows),dtype=np.int32),count)
        blocks=np.arange(len(gids),dtype=np.int64)-np.repeat(np.cumsum(np.r_[0,count[:-1]]),count)
        cached=(torch.tensor(rows,device='cuda',dtype=torch.int64),
                torch.from_numpy(gids).to('cuda'),torch.from_numpy(blocks.astype(np.int32)).to('cuda'))
        page.metadata[key]=cached;return cached

    @torch.no_grad()
    def load_bundle(self,groups,engine):
        for name,z in state_arrays(engine):
            metadata=self._metadata(groups,engine,name)
            if metadata is not None:
                meta,gids,blocks=metadata
                _decode_page[(len(gids),)](self.gpu,meta,gids,blocks,z,256,enable_fp_fusion=False)

    @torch.no_grad()
    def save_bundle(self,groups,engine,seat):
        names={f'reg{seat}','choice' if seat==engine.tree.actor else 'response'}
        for name,z in state_arrays(engine):
            if name not in names:continue
            metadata=self._metadata(groups,engine,name)
            if metadata is not None:
                meta,gids,blocks=metadata
                salt=291129+('reg0','reg1','choice','response').index(name)*131
                _encode_page[(len(gids),)](z,self.gpu,meta,gids,blocks,engine.counter,salt,256,enable_fp_fusion=False)

    @torch.no_grad()
    def finish(self,seat,defer=False):
        for name in (f'reg{seat}','choice' if seat==0 else 'response'):
            begin,end=self.active.ranges[name]
            if begin<end:self.active.host[begin:end].copy_(self.gpu[begin:end],non_blocking=True)
        # Host frames may immediately be inspected or relocated by the parent
        # codec. Keep the old parent-completion visibility guarantee.
        if not defer:torch.cuda.current_stream().synchronize()
        self.active=None
