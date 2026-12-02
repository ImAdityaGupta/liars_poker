"""Passive, lossless full-tree averaging with a separate linear clock.

The accumulator is float32. Exact zero entries are represented by a bitmap;
nonzero float32 values are packed without rounding and then losslessly coded.
Only a bounded chunk is expanded on GPU. This module never writes regrets.
"""
import time
import torch
import triton as tr
import triton.language as tl
from scripts.pbs_gpu_state import GPUStateCodec


@tr.jit
def _count(Z, Mask, Counts, N:tl.constexpr, B:tl.constexpr):
    block=tl.program_id(0);j=block*B+tl.arange(0,B)
    present=tl.load(Z+j,j<N,0.)!=0
    bits=tl.reshape(present,(B//32,32)).to(tl.uint32)
    words=tl.sum(bits << tl.arange(0,32)[None,:],1)
    tl.store(Mask+block*(B//32)+tl.arange(0,B//32),words)
    tl.store(Counts+block,tl.sum(present.to(tl.int32),0))


@tr.jit
def _pack(Z, Offsets, Out, N:tl.constexpr, WORDS:tl.constexpr, B:tl.constexpr):
    block=tl.program_id(0);j=block*B+tl.arange(0,B)
    z=tl.load(Z+j,j<N,0.);nz=z!=0
    rank=tl.cumsum(nz.to(tl.int32),0)-1
    base=tl.load(Offsets+block)
    tl.store(Out+WORDS+base+rank,z,(j<N)&nz)


@tr.jit
def _mask_counts(Packed, Counts, BLOCKS:tl.constexpr, B:tl.constexpr):
    block=tl.program_id(0);w=tl.arange(0,B//32)
    bits=tl.load(Packed+block*(B//32)+w).to(tl.uint32,bitcast=True)
    n=tl.inline_asm_elementwise("popc.b32 $0, $1;",constraints="=r,r",args=[bits],dtype=tl.int32,is_pure=True,pack=1)
    tl.store(Counts+block,tl.sum(n,0))


@tr.jit
def _unpack(Packed, Offsets, Z, N:tl.constexpr, WORDS:tl.constexpr, B:tl.constexpr):
    block=tl.program_id(0);q=tl.arange(0,B);j=block*B+q
    bits=tl.load(Packed+block*(B//32)+q//32).to(tl.uint32,bitcast=True)
    nz=((bits>>(q%32))&1)!=0
    rank=tl.cumsum(nz.to(tl.int32),0)-1;base=tl.load(Offsets+block)
    value=tl.load(Packed+WORDS+base+rank,(j<N)&nz,0.)
    tl.store(Z+j,value,j<N)


@tr.jit
def _real_add(S,P,R,Parents,Packed,Counts,START,SIZE:tl.constexpr,E:tl.constexpr,N:tl.constexpr,H:tl.constexpr,W,FUSED:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);ok=i<SIZE;j=i+START
    hand=j%H;edge=(j//H)%E;batch=j//(E*H)
    node=tl.load(Parents+edge,ok,0)
    own=tl.load(R+(batch*N+node)*H+hand,ok,0.)
    v=(W*own)*tl.load(P+j,ok&(own!=0),0.)
    updated=tl.load(S+i,ok,0.)+v
    tl.store(S+i,updated,ok)
    if FUSED:_write_control(updated,ok,Packed,Counts,tl.program_id(0),B)


@tr.jit
def _latent_add(S,Reg,R,Nodes,Prior,Packed,Counts,START,SIZE:tl.constexpr,C:tl.constexpr,L:tl.constexpr,N:tl.constexpr,H:tl.constexpr,W,FUSED:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);ok=i<SIZE;j=i+START
    hand=j%H;leaf=j//(C*H);batch=leaf//L;node=tl.load(Nodes+leaf%L,ok,0)
    reach=tl.load(R+(batch*N+node)*H+hand,ok,0.)*tl.load(Prior+hand,ok,0.)
    active=ok&(reach!=0);mass=tl.full((B,),0.,tl.float32)
    for c in range(C):mass+=tl.load(Reg+leaf*C*H+c*H+hand,active,0.)
    p=tl.where(mass>1e-30,tl.load(Reg+j,active,0.)/tl.maximum(mass,1e-30),1./C)
    updated=tl.load(S+i,ok,0.)+(W*reach)*p
    tl.store(S+i,updated,ok)
    if FUSED:_write_control(updated,ok,Packed,Counts,tl.program_id(0),B)


@tr.jit
def _write_control(Value,Valid,Packed,Counts,block,B:tl.constexpr):
    present=(Value!=0)&Valid
    words=tl.sum(tl.reshape(present,(B//32,32)).to(tl.uint32)<<tl.arange(0,32)[None,:],1)
    codes=tl.where(words==0,0,tl.where(words==4294967295,1,2)).to(tl.uint32)
    mixed=tl.sum((codes==2).to(tl.int32),0);nonzero=tl.sum(present.to(tl.int32),0)
    control=tl.sum(codes<<(2*tl.arange(0,B//32)),0)|((mixed+nonzero).to(tl.uint32)<<16)
    tl.store(Packed+block,control.to(tl.float32,bitcast=True));tl.store(Counts+block,mixed+nonzero)


class SparseFloatCodec:
    """Bitmap + exact float32 values, using bounded reusable GPU scratch."""
    def __init__(self,chunk=16*2**20,*,max_gib=60,algorithm='BITMAP'):
        if chunk%256:raise ValueError('Average chunks must align to 256 elements')
        self.chunk=chunk;self.algorithm=algorithm
        self.codec=GPUStateCodec('LZ4' if algorithm=='BITMAP' else algorithm,'f32',host_mode='slab',reuse_output=True)
        self.codec.pool.max_bytes=int(max_gib*2**30);self.codec.pool.block_bytes=2**30
        self.scratch=torch.empty(chunk,device='cuda')
        self.encoded=torch.empty(chunk+chunk//32,device='cuda')
        self.encode_ring=[self.encoded,torch.empty_like(self.encoded)] if algorithm=='BITMAP' else [self.encoded]
        self.encode_done=[None]*len(self.encode_ring);self.next_slot=0
        self.copy_stream=torch.cuda.Stream() if algorithm=='BITMAP' else None
        self.counts=torch.empty(chunk//256,dtype=torch.int32,device='cuda')
        self.offsets=torch.empty(chunk//256+1,dtype=torch.int32,device='cuda');self.offsets[0]=0

    @torch.no_grad()
    def load(self,frame,n):
        z=self.scratch[:n]
        if frame is None:z.zero_();return z
        if self.algorithm=='BITMAP':
            self.select_buffer()
            if getattr(frame,'average_ready',None) is not None:
                torch.cuda.current_stream().wait_event(frame.average_ready)
            packed=self.encoded[:frame.numel]
            packed.view(torch.uint8).copy_(frame.payload,non_blocking=frame.payload.is_pinned())
            blocks=tr.cdiv(n,256)
            _control_counts[(tr.cdiv(blocks,256),)](packed,self.counts,blocks,256)
            torch.cumsum(self.counts[:blocks],0,out=self.offsets[1:blocks+1])
            _block_unpack[(blocks,)](packed,self.offsets,z,n,blocks,256)
            return z
        packed=self.encoded[:frame.numel]
        self.codec.load(frame,packed,'reg0')
        blocks=tr.cdiv(n,256);words=blocks*8
        _mask_counts[(blocks,)](packed,self.counts,blocks,256)
        torch.cumsum(self.counts[:blocks],0,out=self.offsets[1:blocks+1])
        _unpack[(blocks,)](packed,self.offsets,z,n,words,256)
        return z

    @torch.no_grad()
    def save(self,z,previous=None,*,counted=False):
        n=z.numel();blocks=tr.cdiv(n,256);words=blocks*8
        if self.algorithm=='BITMAP':
            self.select_buffer()
            if not counted:_block_count[(blocks,)](z,self.encoded,self.counts,n,256)
            torch.cumsum(self.counts[:blocks],0,out=self.offsets[1:blocks+1])
            count=int(self.offsets[blocks])
            if count==0:
                if previous is not None:self.codec.pool.release(previous.payload_slot)
                return None
            _block_pack[(blocks,)](z,self.offsets,self.encoded,n,blocks,256)
            size=(blocks+count)*4;pool=self.codec.pool
            if previous is not None and previous.payload_slot.size>=size:
                payload=previous.payload.as_strided((size,),(1,));slot=previous.payload_slot
            else:payload,slot=pool.allocate(size)
            ready=torch.cuda.Event();ready.record()
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(ready)
                payload.copy_(self.encoded[:blocks+count].view(torch.uint8),non_blocking=True)
                done=torch.cuda.Event();done.record()
            self.encode_done[self.next_slot]=done
            self.next_slot=(self.next_slot+1)%len(self.encode_ring)
            if previous is not None and previous.payload_slot is not slot:pool.release(previous.payload_slot)
            pool.trim(slot,size)
            from scripts.pbs_gpu_state import RegretFrame
            frame=RegretFrame(payload,None,blocks+count,(blocks+count,),'f32',slot)
            frame.average_ready=done
            return frame
        _count[(blocks,)](z,self.encoded.view(torch.int32),self.counts,n,256)
        torch.cumsum(self.counts[:blocks],0,out=self.offsets[1:blocks+1])
        count=int(self.offsets[blocks])
        if count==0:
            if previous is not None:self.codec.pool.release(previous.payload_slot)
            return None
        _pack[(blocks,)](z,self.offsets,self.encoded,n,words,256)
        return self.codec.save(self.encoded[:words+count],'reg0',0,previous)

    def select_buffer(self):
        done=self.encode_done[self.next_slot]
        if done is not None:torch.cuda.current_stream().wait_event(done)
        self.encoded=self.encode_ring[self.next_slot]


@tr.jit
def _block_count(Z, Packed, Counts, N:tl.constexpr,B:tl.constexpr):
    block=tl.program_id(0);q=tl.arange(0,B);j=block*B+q
    present=tl.load(Z+j,j<N,0.)!=0
    words=tl.sum(tl.reshape(present,(B//32,32)).to(tl.uint32)<<tl.arange(0,32)[None,:],1)
    codes=tl.where(words==0,0,tl.where(words==4294967295,1,2)).to(tl.uint32)
    mixed=tl.sum((codes==2).to(tl.int32),0);nonzero=tl.sum(present.to(tl.int32),0)
    control=tl.sum(codes<<(2*tl.arange(0,B//32)),0)|((mixed+nonzero).to(tl.uint32)<<16)
    tl.store(Packed+block,control.to(tl.float32,bitcast=True));tl.store(Counts+block,mixed+nonzero)


@tr.jit
def _block_pack(Z, Offsets, Packed, N:tl.constexpr,BLOCKS:tl.constexpr,B:tl.constexpr):
    block=tl.program_id(0);q=tl.arange(0,B);j=block*B+q
    value=tl.load(Z+j,j<N,0.);present=value!=0
    words=tl.sum(tl.reshape(present,(B//32,32)).to(tl.uint32)<<tl.arange(0,32)[None,:],1)
    mixed=(words!=0)&(words!=4294967295);mr=tl.cumsum(mixed.to(tl.int32),0)-1
    count=tl.sum(mixed.to(tl.int32),0);base=BLOCKS+tl.load(Offsets+block)
    tl.store(Packed+base+mr,words.to(tl.float32,bitcast=True),mixed)
    rank=tl.cumsum(present.to(tl.int32),0)-1
    tl.store(Packed+base+count+rank,value,present&(j<N))


@tr.jit
def _control_counts(Packed, Counts, BLOCKS:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);ok=i<BLOCKS
    c=tl.load(Packed+i,ok,0.).to(tl.uint32,bitcast=True)
    tl.store(Counts+i,(c>>16).to(tl.int32),ok)


@tr.jit
def _block_unpack(Packed, Offsets, Z, N:tl.constexpr,BLOCKS:tl.constexpr,B:tl.constexpr):
    block=tl.program_id(0);q=tl.arange(0,B);j=block*B+q;w=tl.arange(0,B//32)
    control=tl.load(Packed+block).to(tl.uint32,bitcast=True);codes=(control>>(2*w))&3
    mixed=codes==2;mr=tl.cumsum(mixed.to(tl.int32),0)-1
    count=tl.sum(mixed.to(tl.int32),0);base=BLOCKS+tl.load(Offsets+block)
    mask=tl.load(Packed+base+mr,mixed,0.).to(tl.uint32,bitcast=True)
    mask=tl.where(codes==1,4294967295,mask)
    bits=tl.reshape(tl.broadcast_to(mask[:,None],(B//32,32)),(B,))
    present=((bits>>(q%32))&1)!=0;rank=tl.cumsum(present.to(tl.int32),0)-1
    value=tl.load(Packed+base+count+rank,present&(j<N),0.)
    tl.store(Z+j,value,j<N)


class OnlineAverage:
    version=1
    def __init__(self,start,*,chunk=16*2**20,max_gib=60,algorithm='BITMAP'):
        self.start=int(start);self.count=0;self.sparse=SparseFloatCodec(chunk,max_gib=max_gib,algorithm=algorithm)
        self.frames={};self.shapes={};self.seconds=0.
        self.children={}

    @property
    def bytes(self):return self.sparse.codec.pool.used

    def metadata(self):
        return dict(version=self.version,start=self.start,count=self.count,chunk=self.sparse.chunk,
                    algorithm=self.sparse.algorithm,shapes=[dict(key=k,arrays=v) for k,v in self.shapes.items()],
                    children=self.children)

    @torch.no_grad()
    def record(self,key,e,prefix,priors,iteration):
        if iteration-self.start!=self.count:raise ValueError('Average/solver clock mismatch')
        tick=time.perf_counter();weight=float(self.count+1)
        supported=[bool(torch.any(p)) for p in prefix]
        reaches=e.scratch_reaches(e.p,*e.ones)
        for s in (0,1):reaches[s].mul_(prefix[s][:,None])
        arrays=[('reg0',e.p[0],0,False),('reg1',e.p[1],1,False),
                ('choice',e.choice_reg,e.tree.actor,True),('response',e.response_reg,1-e.tree.actor,True)]
        shape={name:list(z.shape) for name,z,_,_ in arrays}
        if key in self.shapes and self.shapes[key]!=shape:raise ValueError('Average topology changed')
        self.shapes[key]=shape
        for name,z,seat,latent in arrays:
            if not supported[seat]:continue
            for begin in range(0,z.numel(),self.sparse.chunk):
                size=min(self.sparse.chunk,z.numel()-begin);fk=(key,name,begin)
                old=self.frames.get(fk);out=self.sparse.load(old,size)
                fused=self.sparse.algorithm=='BITMAP'
                if fused:self.sparse.select_buffer()
                if latent:
                    _latent_add[(tr.cdiv(size,256),)](out,z,reaches[seat],e.tree.boundary,priors[seat],self.sparse.encoded,self.sparse.counts,
                        begin,size,z.shape[1],len(e.tree.boundary),e.tree.n,len(e.d),weight,fused,256,enable_fp_fusion=False)
                else:
                    _real_add[(tr.cdiv(size,256),)](out,z,reaches[seat],e.tree.parents[seat],self.sparse.encoded,self.sparse.counts,
                        begin,size,z.shape[1],e.tree.n,len(e.d),weight,fused,256,enable_fp_fusion=False)
                try:self.frames[fk]=self.sparse.save(out,old,counted=fused)
                except MemoryError:
                    # Support grows monotonically; pack live slabs before
                    # treating allocator fragmentation as a capacity failure.
                    self.sparse.codec.pool.compact(self.frames.values())
                    self.frames[fk]=self.sparse.save(out,old)
        self.seconds+=time.perf_counter()-tick

    def finish(self,iteration):
        if iteration!=self.start+self.count+1:raise ValueError('Nonconsecutive averaged update')
        self.count+=1

    @torch.no_grad()
    def read_array(self,key,name,out):
        if list(out.shape)!=self.shapes[key][name]:raise ValueError('Average shape mismatch')
        flat=out.reshape(-1)
        for begin in range(0,out.numel(),self.sparse.chunk):
            n=min(self.sparse.chunk,out.numel()-begin)
            flat[begin:begin+n].copy_(self.sparse.load(self.frames.get((key,name,begin)),n))
