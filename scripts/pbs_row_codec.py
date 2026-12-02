"""Row-scaled storage preserving repetition across public histories.

Each row is one action's values over private hands. Repeated normalized rows
use the same counter/hand random variates, so compression can retain repetition.
Arithmetic remains float32; the storage approximation needs its own gate.
"""
import torch
import triton as tr
import triton.language as tl


@tr.jit
def _encode(X,Q,S,Counter,H:tl.constexpr,ROWS:tl.constexpr,SALT:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0);h=tl.arange(0,B);ok=h<H
    x=tl.load(X+row*H+h,ok,0.);scale=tl.maximum(tl.max(tl.abs(x)),1e-30);z=x/scale
    spacing=tl.exp2(tl.maximum(tl.floor(tl.log2(tl.maximum(z,2.**-24)))-10.,-24.))
    lower=tl.floor(z/spacing)*spacing;fraction=(z-lower)/spacing
    random=tl.rand(tl.load(Counter).to(tl.uint32)*747796405+SALT,h)
    nearest=z.to(tl.float16).to(tl.float32)
    on_grid=tl.abs(z-nearest)<=4.*1.1920928955078125e-7*tl.maximum(tl.abs(z),2.**-24)
    z=tl.where(on_grid,nearest,lower+tl.where(random<fraction,spacing,0.))
    tl.store(Q+row*H+h,z.to(tl.float16),ok);tl.store(S+row,scale)


@tr.jit
def _decode(Q,S,X,H:tl.constexpr,ROWS:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0);h=tl.arange(0,B);ok=h<H
    q=tl.load(Q+row*H+h,ok,0.).to(tl.float32)
    tl.store(X+row*H+h,q*tl.load(S+row),ok)


class RowHalf:
    def __init__(self,z,*,salt=1):
        self.h=z.shape[-1];self.rows=z.numel()//self.h;self.salt=salt
        self.q=torch.empty(z.numel(),device=z.device,dtype=torch.float16)
        self.scale=torch.empty(self.rows,device=z.device,dtype=torch.float32)

    def encode(self,z,counter):
        if self.rows:_encode[(self.rows,)](z,self.q,self.scale,counter,self.h,self.rows,self.salt,tr.next_power_of_2(self.h),
                                          enable_fp_fusion=False)
        return self.q,self.scale

    def decode(self,z):
        if self.rows:_decode[(self.rows,)](self.q,self.scale,z,self.h,self.rows,tr.next_power_of_2(self.h),enable_fp_fusion=False)

    def roundtrip(self,z,counter):self.encode(z,counter);self.decode(z)
