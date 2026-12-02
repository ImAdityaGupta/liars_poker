"""Batched frontier contractions using three-term TF32 tensor-core products."""
import triton as tr
import triton.language as tl


@tr.jit
def _batched(A,B,C,M,N:tl.constexpr,K:tl.constexpr,
             AB,AM:tl.constexpr,AK:tl.constexpr,
             BB:tl.constexpr,BK:tl.constexpr,BN:tl.constexpr,
             BM:tl.constexpr,B_N:tl.constexpr,B_K:tl.constexpr):
    batch=tl.program_id(2)
    m=tl.program_id(0)*BM+tl.arange(0,BM)
    n=tl.program_id(1)*B_N+tl.arange(0,B_N)
    kk=tl.arange(0,B_K)
    acc=tl.full((BM,B_N),0,tl.float32)
    for start in range(tr.cdiv(K,B_K)):
        k=start*B_K+kk
        a=tl.load(A+batch*AB+m[:,None]*AM+k[None,:]*AK,(m[:,None]<M)&(k[None,:]<K),0)
        b=tl.load(B+batch*BB+k[:,None]*BK+n[None,:]*BN,(k[:,None]<K)&(n[None,:]<N),0)
        acc+=tl.dot(a,b,input_precision='tf32x3')
    tl.store(C+batch*M*N+m[:,None]*N+n[None,:],acc,(m[:,None]<M)&(n[None,:]<N))


def game_bmm(a,b,out,config=(32,64,32,4)):
    bm,bn,bk,warps=config[:4];stages=config[4] if len(config)>4 else 2
    batch,m,k=a.shape;n=b.shape[-1]
    assert b.shape==(batch,k,n) and out.shape==(batch,m,n)
    _batched[(tr.cdiv(m,bm),tr.cdiv(n,bn),batch)](a,b,out,m,n,k,*a.stride(),*b.stride(),bm,bn,bk,
                                               num_warps=warps,num_stages=stages,enable_fp_fusion=False)
    return out
