"""Losslessly shuffle fixed12 integers before entropy compression.

Low bytes occupy one contiguous plane. Two high nibbles occupy each byte of
the second plane. This preserves all integers but separates their very
different entropy distributions. Quantization and its counters are unchanged.
"""
import triton as tr
import triton.language as tl


@tr.jit
def encode_split12(X,P,S,Counter,N:tl.constexpr,SALT:tl.constexpr,B:tl.constexpr):
    block=tl.program_id(0);i=block*B+tl.arange(0,B);x=tl.load(X+i,i<N,0.)
    scale=tl.maximum(tl.max(tl.abs(x)),1e-30)
    z=x/scale*4095;lower=tl.floor(z);fraction=z-lower
    step=tl.load(Counter).to(tl.uint32);random=tl.rand(step*747796405+SALT,i)
    nearest=tl.floor(z+.5)
    on_grid=tl.abs(z-nearest)<=4.*1.1920928955078125e-7*tl.maximum(tl.abs(z),1.)
    q=tl.where(on_grid,nearest,lower+tl.where(random<fraction,1.,0.))
    q=tl.minimum(tl.maximum(q,0.),4095).to(tl.uint32)
    tl.store(P+i,(q&255).to(tl.uint8),i<N)
    qq=tl.reshape(q>>8,(B//2,2));col=tl.arange(0,2)
    even=tl.sum(tl.where(col[None,:]==0,qq,0),1)
    odd=tl.sum(tl.where(col[None,:]==1,qq,0),1)
    pairs=block*(B//2)+tl.arange(0,B//2)
    tl.store(P+N+pairs,(even|(odd<<4)).to(tl.uint8),pairs<(N+1)//2)
    tl.store(S+block,scale)


@tr.jit
def split12(Q,P,N:tl.constexpr,B:tl.constexpr):
    pair=tl.program_id(0)*B+tl.arange(0,B);aidx=2*pair;bidx=aidx+1
    a=tl.load(Q+aidx,aidx<N,0).to(tl.uint32)
    b=tl.load(Q+bidx,bidx<N,0).to(tl.uint32)
    tl.store(P+aidx,(a&255).to(tl.uint8),aidx<N)
    tl.store(P+bidx,(b&255).to(tl.uint8),bidx<N)
    tl.store(P+N+pair,((a>>8)|((b>>8)<<4)).to(tl.uint8),aidx<N)


@tr.jit
def unsplit12(P,Q,N:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);ok=i<N
    lo=tl.load(P+i,ok,0).to(tl.uint32)
    hi=tl.load(P+N+i//2,ok,0).to(tl.uint32)
    q=lo|(((hi>>((i%2)*4))&15)<<8)
    tl.store(Q+i,q.to(tl.int16),ok)


@tr.jit
def decode_split12(P,S,Z,N:tl.constexpr,B:tl.constexpr):
    block=tl.program_id(0);i=block*B+tl.arange(0,B);ok=i<N
    lo=tl.load(P+i,ok,0).to(tl.uint32)
    hi=tl.load(P+N+i//2,ok,0).to(tl.uint32)
    q=(lo|(((hi>>((i%2)*4))&15)<<8)).to(tl.float32)
    scale=tl.load(S+block)
    value=tl.div_rn(q,tl.full((),4095,tl.float32))*scale
    tl.store(Z+i,tl.where(q==4095,scale,value),ok)


@tr.jit
def decode_normalize12(P,S,Z,Out,Starts,Degrees,E,H:tl.constexpr,N,A:tl.constexpr,BH:tl.constexpr):
    g=tl.program_id(0);b=tl.program_id(1);h=tl.program_id(2)*BH+tl.arange(0,BH)
    a=tl.arange(0,A);first=tl.load(Starts+g);n=tl.load(Degrees+g)
    off=(b*E+first+a[:,None])*H+h[None,:]
    valid=(a[:,None]<n)&(h[None,:]<H)
    lo=tl.load(P+off,valid,0).to(tl.uint32)
    hi=tl.load(P+N+off//2,valid,0).to(tl.uint32)
    q=(lo|(((hi>>((off%2)*4))&15)<<8)).to(tl.float32)
    scale=tl.load(S+off//256,valid,0.)
    value=tl.div_rn(q,tl.full((),4095,tl.float32))*scale
    z=tl.where(q==4095,scale,value)
    mass=tl.sum(z,0)
    p=tl.where(mass[None,:]>0,z/tl.maximum(mass[None,:],1.17549435e-38),1./n)
    tl.store(Z+off,z,valid);tl.store(Out+off,p,valid)
