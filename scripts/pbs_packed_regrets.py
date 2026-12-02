"""Bit-pack the existing 12-bit regret integers; no extra quantization."""
import triton as tr
import triton.language as tl


@tr.jit
def pack12(Q,P,N:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);pairs=(N+1)//2;ok=i<pairs
    a=tl.load(Q+2*i,2*i<N,0).to(tl.uint32)
    b=tl.load(Q+2*i+1,2*i+1<N,0).to(tl.uint32)
    value=a|(b<<12)
    for byte in tl.static_range(3):tl.store(P+3*i+byte,((value>>(8*byte))&255).to(tl.uint8),ok)


@tr.jit
def decode12(P,S,Z,N:tl.constexpr,B:tl.constexpr):
    block=tl.program_id(0);i=block*B+tl.arange(0,B);ok=i<N;pair=i//2
    value=tl.full((B,),0,tl.uint32)
    for byte in tl.static_range(3):value|=tl.load(P+3*pair+byte,ok,0).to(tl.uint32)<<(8*byte)
    q=((value>>((i%2)*12))&4095).to(tl.float32);scale=tl.load(S+block)
    result=tl.div_rn(q,tl.full((),4095,tl.float32))*scale
    tl.store(Z+i,tl.where(q==4095,scale,result),ok)
