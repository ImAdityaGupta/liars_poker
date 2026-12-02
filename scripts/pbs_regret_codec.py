"""Scaled float16 storage with float32 CFR arithmetic and optional dithering.

This is explicitly a numerical approximation. The lossless backend remains the
reference; deployment requires policy/value drift checks. Counter-based rounding
is reproducible during delayed-average replay and restart.
"""
import torch
import triton as tr
import triton.language as tl


@tr.jit
def _encode(X,Q,S,Counter,N:tl.constexpr,SALT:tl.constexpr,STOCHASTIC:tl.constexpr,B:tl.constexpr):
    block=tl.program_id(0);i=block*B+tl.arange(0,B);x=tl.load(X+i,i<N,0.)
    scale=tl.maximum(tl.max(tl.abs(x)),1e-30)
    z=x/scale
    if STOCHASTIC:
        spacing=tl.exp2(tl.maximum(tl.floor(tl.log2(tl.maximum(z,2.**-24)))-10.,-24.))
        lower=tl.floor(z/spacing)*spacing
        fraction=(z-lower)/spacing
        step=tl.load(Counter).to(tl.uint32)
        random=tl.rand(step*747796405+SALT,i)
        nearest=z.to(tl.float16).to(tl.float32)
        # Decoding and re-encoding an unchanged value must be idempotent.
        # Float32 multiply/divide can move an exact half-grid value by an ulp;
        # do not turn that roundoff into a stochastic random walk.
        on_grid=tl.abs(z-nearest)<=4.*1.1920928955078125e-7*tl.maximum(tl.abs(z),2.**-24)
        z=tl.where(on_grid,nearest,lower+tl.where(random<fraction,spacing,0.))
    tl.store(Q+i,z.to(tl.float16),i<N);tl.store(S+block,scale)


@tr.jit
def _decode(Q,S,X,N:tl.constexpr,B:tl.constexpr):
    block=tl.program_id(0);i=block*B+tl.arange(0,B)
    x=tl.load(Q+i,i<N,0.).to(tl.float32)*tl.load(S+block)
    tl.store(X+i,x,i<N)


class ScaledHalf:
    def __init__(self, tensor, *, stochastic=True, salt=1, block=256):
        self.q=torch.empty(tensor.numel(),device=tensor.device,dtype=torch.float16)
        self.scale=torch.empty(tr.cdiv(tensor.numel(),block),device=tensor.device,dtype=torch.float32)
        self.stochastic,self.salt,self.block=stochastic,salt,block

    def encode(self,tensor,counter):
        if tensor.numel():
            _encode[(len(self.scale),)](tensor,self.q,self.scale,counter,tensor.numel(),self.salt,self.stochastic,self.block,
                                       enable_fp_fusion=False)
        return self.q,self.scale

    def decode(self,tensor):
        if tensor.numel():
            _decode[(len(self.scale),)](self.q,self.scale,tensor,tensor.numel(),self.block,enable_fp_fusion=False)

    def roundtrip(self,tensor,counter):
        self.encode(tensor,counter);self.decode(tensor)


@tr.jit
def _encode_fixed(X,Q,S,Counter,N:tl.constexpr,SALT:tl.constexpr,BITS:tl.constexpr,B:tl.constexpr):
    block=tl.program_id(0);i=block*B+tl.arange(0,B);x=tl.load(X+i,i<N,0.)
    scale=tl.maximum(tl.max(tl.abs(x)),1e-30);levels=(1<<BITS)-1
    z=x/scale*levels;lower=tl.floor(z);fraction=z-lower
    step=tl.load(Counter).to(tl.uint32);random=tl.rand(step*747796405+SALT,i)
    nearest=tl.floor(z+.5)
    on_grid=tl.abs(z-nearest)<=4.*1.1920928955078125e-7*tl.maximum(tl.abs(z),1.)
    q=tl.where(on_grid,nearest,lower+tl.where(random<fraction,1.,0.))
    tl.store(Q+i,tl.minimum(tl.maximum(q,0.),levels).to(tl.int16),i<N);tl.store(S+block,scale)


@tr.jit
def _decode_fixed(Q,S,X,N:tl.constexpr,BITS:tl.constexpr,B:tl.constexpr):
    block=tl.program_id(0);i=block*B+tl.arange(0,B)
    q=tl.load(Q+i,i<N,0).to(tl.float32);scale=tl.load(S+block);levels=(1<<BITS)-1
    # Preserve the block maximum exactly; otherwise every unchanged reload can
    # slightly change the next scale and cause a quantization random walk.
    x=tl.div_rn(q,tl.full((),(1<<BITS)-1,tl.float32))*scale
    x=tl.where(q==levels,scale,x)
    tl.store(X+i,x,i<N)


class ScaledFixed(ScaledHalf):
    def __init__(self,tensor,*,bits=12,salt=1,block=256):
        self.q=torch.empty(tensor.numel(),device=tensor.device,dtype=torch.int16)
        self.scale=torch.empty(tr.cdiv(tensor.numel(),block),device=tensor.device,dtype=torch.float32)
        self.bits,self.salt,self.block=bits,salt,block

    def encode(self,tensor,counter):
        if tensor.numel():
            _encode_fixed[(len(self.scale),)](tensor,self.q,self.scale,counter,tensor.numel(),self.salt,self.bits,self.block,
                                             enable_fp_fusion=False)
        return self.q,self.scale

    def decode(self,tensor):
        if tensor.numel():
            _decode_fixed[(len(self.scale),)](self.q,self.scale,tensor,tensor.numel(),self.bits,self.block,
                                             enable_fp_fusion=False)


def make_codec(tensor,precision,salt):
    if precision=='rowhalf':
        from scripts.pbs_row_codec import RowHalf
        return RowHalf(tensor,salt=salt)
    if precision.startswith('fixed'):
        parts=precision[5:].split('b');bits=int(parts[0]);block=int(parts[1]) if len(parts)>1 else 256
        return ScaledFixed(tensor,bits=bits,salt=salt,block=block)
    return ScaledHalf(tensor,stochastic=precision=='stochastic',salt=salt)
