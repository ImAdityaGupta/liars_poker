"""Skip unreachable public prefixes without changing reduction dimensions.

Keep the original padded axes and reduction tree. Only omit DP iterations
strictly before this batch member's starting state, whose occupancy is zero.
"""
import torch
from scripts.pbs_last_claim_fast import FastRangeGames

_kernels = None


def kernels():
    global _kernels
    if _kernels is not None:return _kernels
    import triton
    import triton.language as tl

    @triton.jit
    def value_kernel(P,C,V,S,H:tl.constexpr,K:tl.constexpr,START:tl.constexpr,NS:tl.constexpr,NP:tl.constexpr):
        b=tl.program_id(0)
        pair=tl.program_id(1)*NP+tl.arange(0,NP)
        i,j=pair//H,pair%H
        states=START+tl.arange(0,NS)
        v0=tl.full((NS,NP),0.,tl.float32)
        v1=tl.full((NS,NP),0.,tl.float32)
        initial=tl.load(S+b)
        for s in range(K,initial-1,-1):
            mask=(states[:,None]>s)&(states[:,None]<=K)&(pair[None,:]<H*H)
            p0=tl.load(P+(((b*2)*(K+1)+s)*H+i[None,:])*(K+1)+states[:,None],mask,0.)
            p1=tl.load(P+(((b*2+1)*(K+1)+s)*H+j[None,:])*(K+1)+states[:,None],mask,0.)
            z0,z1=tl.sum(p0*v1,0),tl.sum(p1*v0,0)
            if s>0:
                c=tl.load(C+(s-1)*H*H+pair,pair<H*H,0.)
                a0=tl.load(P+(((b*2)*(K+1)+s)*H+i)*(K+1),pair<H*H,0.)
                a1=tl.load(P+(((b*2+1)*(K+1)+s)*H+j)*(K+1),pair<H*H,0.)
                z0,z1=z0+a0*c,z1-a1*c
            v0=tl.where(states[:,None]==s,z0[None,:],v0)
            v1=tl.where(states[:,None]==s,z1[None,:],v1)
        mask=(states[:,None]<=K)&(pair[None,:]<H*H)
        tl.store(V+((b*2)*(K+1)+states[:,None])*H*H+pair[None,:],v0,mask)
        tl.store(V+((b*2+1)*(K+1)+states[:,None])*H*H+pair[None,:],v1,mask)

    @triton.jit
    def reach_kernel(P,J,S,A,W,H:tl.constexpr,K:tl.constexpr,START:tl.constexpr,NS:tl.constexpr,NP:tl.constexpr):
        b=tl.program_id(0)
        pair=tl.program_id(1)*NP+tl.arange(0,NP)
        i,j=pair//H,pair%H
        states=START+tl.arange(0,NS)
        w0=tl.full((NS,NP),0.,tl.float32)
        w1=tl.full((NS,NP),0.,tl.float32)
        joint=tl.load(J+b*H*H+pair,pair<H*H,0.)
        initial,actor=tl.load(S+b),tl.load(A+b)
        for s in range(initial,K+1):
            mask=(states[:,None]<s)&(pair[None,:]<H*H)
            p0=tl.load(P+(((b*2)*(K+1)+states[:,None])*H+i[None,:])*(K+1)+s,mask,0.)
            p1=tl.load(P+(((b*2+1)*(K+1)+states[:,None])*H+j[None,:])*(K+1)+s,mask,0.)
            z0=tl.sum(p1*w1,0)+tl.where((s==initial)&(actor==0),joint,0.)
            z1=tl.sum(p0*w0,0)+tl.where((s==initial)&(actor==1),joint,0.)
            w0=tl.where(states[:,None]==s,z0[None,:],w0)
            w1=tl.where(states[:,None]==s,z1[None,:],w1)
        mask=(states[:,None]<=K)&(pair[None,:]<H*H)
        tl.store(W+((b*2)*(K+1)+states[:,None])*H*H+pair[None,:],w0,mask)
        tl.store(W+((b*2+1)*(K+1)+states[:,None])*H*H+pair[None,:],w1,mask)

    _kernels=value_kernel,reach_kernel
    return _kernels


class LiveSuffixRangeGames(FastRangeGames):
    def evaluate(self,p):
        if not p.is_cuda:return super().evaluate(p)
        assert p.is_contiguous() and p.dtype==torch.float32
        v=self.d.new_zeros(self.b,2,self.k+1,self.h,self.h)
        kernels()[0][(self.b,(self.h*self.h+self.pair_tile-1)//self.pair_tile)](p,self.call,v,self.states,**self._args())
        return v

    def occupancy(self,p):
        if not p.is_cuda:return super().occupancy(p)
        w=self.d.new_zeros(self.b,2,self.k+1,self.h,self.h)
        kernels()[1][(self.b,(self.h*self.h+self.pair_tile-1)//self.pair_tile)](p,self.joint,self.states,self.actors,w,**self._args())
        return w
