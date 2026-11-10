"""Fused terminal-only alternating CFR+; reference Tree supplies exact evaluation.

No neural leaves, sampling or changed averaging. Group nodes by depth/latest
claim so each kernel has a fixed degree. Arrays retain the reference edge order.
"""
import time
import torch
import triton
import triton.language as tl


@triton.jit
def _reach(P,R0,R1,PAR,INCOMING,N,E,H:tl.constexpr,
           START,COUNT,B,ACTOR:tl.constexpr,
           BLOCK:tl.constexpr):
    z=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    valid=z<B*COUNT*H
    h=z%H; node=START+(z//H)%COUNT; b=z//(COUNT*H)
    par=tl.load(PAR+node,valid,0);edge=tl.load(INCOMING+node,valid,0)
    prob=tl.load(P+(b*E+edge)*H+h,valid,0)
    x=tl.load(R0+(b*N+par)*H+h,valid,0)
    y=tl.load(R1+(b*N+par)*H+h,valid,0)
    if ACTOR==0:x=x*prob
    else:y=y*prob
    tl.store(R0+(b*N+node)*H+h,x,valid)
    tl.store(R1+(b*N+node)*H+h,y,valid)


@triton.jit
def _back(P,REG,V,OPP,U,OFFSET,CHILD,N,E,H:tl.constexpr,
          START,COUNT,B,DEG,
          LAST,ACTOR:tl.constexpr,SEAT:tl.constexpr,
          ROWS:tl.constexpr,A:tl.constexpr,HH:tl.constexpr):
    z=tl.program_id(0)*ROWS+tl.arange(0,ROWS)
    valid=z<B*COUNT*H
    h=z%H; node=START+(z//H)%COUNT; b=z//(COUNT*H)
    off=tl.load(OFFSET+node,valid,0)
    opp=tl.arange(0,HH)
    reach=tl.load(OPP+(b[:,None]*N+node[:,None])*H+opp[None,:],valid[:,None]&(opp[None,:]<H),0)
    if ACTOR!=SEAT:
        reach=reach*tl.load(P+(b[:,None]*E+off[:,None])*H+opp[None,:],valid[:,None]&(opp[None,:]<H),0)
    if SEAT==0:
        payoff=tl.load(U+(LAST*H+h[:,None])*H+opp[None,:],valid[:,None]&(opp[None,:]<H),0)
    else:
        payoff=-tl.load(U+(LAST*H+opp[None,:])*H+h[:,None],valid[:,None]&(opp[None,:]<H),0)
    if ACTOR==0:payoff=-payoff
    call=tl.sum(payoff*reach,1)
    action=tl.arange(0,A)
    edges=off[:,None]+action[None,:]
    mask=valid[:,None]&(action[None,:]<DEG)
    child=tl.load(CHILD+edges,mask&(action[None,:]>0),0)
    q=tl.load(V+(b[:,None]*N+child)*H+h[:,None],mask&(action[None,:]>0),0)
    q=tl.where(action[None,:]==0,call[:,None],q)
    prob=tl.load(P+(b[:,None]*E+edges)*H+h[:,None],mask,0)
    if ACTOR==SEAT:
        value=tl.sum(tl.where(mask,q*prob,0),1)
    else:
        value=tl.sum(tl.where(mask,q,0),1)
    tl.store(V+(b*N+node)*H+h,value,valid)
    if ACTOR==SEAT:
        reg=tl.load(REG+(b[:,None]*E+edges)*H+h[:,None],mask,0)
        reg=tl.maximum(0,reg+q-value[:,None])
        reg=tl.where(mask,reg,0)
        total=tl.sum(reg,1)
        scale=tl.where((total>0)&(total<1.e-20),1.e20,1.)
        denominator=tl.where(total>0,total*scale,1.)
        pi=tl.where(total[:,None]>0,(reg*scale[:,None])/denominator[:,None],1./DEG)
        tl.store(REG+(b[:,None]*E+edges)*H+h[:,None],reg,mask)
        tl.store(P+(b[:,None]*E+edges)*H+h[:,None],pi,mask)


@triton.jit
def _average(P,AVG,R0,R1,PARENT,ACTORS,COUNTER,N,E,
             H:tl.constexpr,B,BLOCK:tl.constexpr):
    z=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK);valid=z<B*E*H
    h=z%H;edge=(z//H)%E;b=z//(E*H)
    par=tl.load(PARENT+edge,valid,0);actor=tl.load(ACTORS+par,valid,0)
    x=tl.load(R0+(b*N+par)*H+h,valid,0);y=tl.load(R1+(b*N+par)*H+h,valid,0)
    prob=tl.load(P+z,valid,0);old=tl.load(AVG+z,valid,0);counter=tl.load(COUNTER)
    tl.store(AVG+z,old+counter*tl.where(actor==0,x,y)*prob,valid)


@torch.no_grad()
def solve_terminal(tree,x,y,updates=256,graph=True,profile=None,rows=128,cache=None):
    assert tree.device.type=='cuda' and not len(tree.boundary) and tree.last>=0
    n,e,h,b=tree.n,tree.e,tree.h,len(x)
    cache_key=(id(tree),b,graph,rows)
    if cache is not None and cache_key in cache:
        return cache[cache_key](x,y,updates,profile)
    p=tree.uniform.expand(b,-1,-1).clone();reg=torch.zeros_like(p);avg=torch.zeros_like(p)
    r=[p.new_zeros((b,n,h)) for _ in range(2)];v=p.new_zeros((b,n,h));counter=p.new_zeros(())
    r[0][:,0]=x;r[1][:,0]=y
    par=torch.zeros(n,device=x.device,dtype=torch.long);incoming=torch.zeros_like(par)
    raised=(tree.child>=0).nonzero().flatten()
    par[tree.child[raised]]=tree.parent[raised];incoming[tree.child[raised]]=raised
    u=((2*tree.t-1)*tree.d[:,:,None]).permute(2,0,1).contiguous()
    # Reference nodes are depth ordered, and numeric mask order groups latest claims.
    levels=[];groups=[]
    lasts=tree.lasts.cpu().tolist()
    for depth,level in enumerate(tree.levels):
        nodes=level['nodes'].cpu().tolist()
        if not nodes:continue
        assert nodes==list(range(nodes[0],nodes[0]+len(nodes)))
        if depth:levels.append((nodes[0],len(nodes),(tree.actor+depth-1)%2))
        start=nodes[0]
        end_level=nodes[-1]+1
        while start<end_level:
            end=start+1
            while end<end_level and lasts[end]==lasts[start]:end+=1
            groups.append((start,end-start,tree.k-lasts[start],lasts[start],level['actor']))
            start=end

    def reach():
        for start,count,actor in levels:
            _reach[(triton.cdiv(b*count*h,256),)](p,r[0],r[1],par,incoming,n,e,h,start,count,b,actor,256)

    def step():
        for seat in (0,1):
            reach()
            for start,count,degree,last,actor in reversed(groups):
                _back[(triton.cdiv(b*count*h,rows),)](p,reg,v,r[1-seat],u,tree.offsets,tree.child,
                    n,e,h,start,count,b,degree,last,actor,seat,rows,triton.next_power_of_2(degree),16,
                    enable_fp_fusion=False)
        reach();counter.add_(1)
        _average[(triton.cdiv(b*e*h,256),)](p,avg,r[0],r[1],tree.parent,tree.actors,counter,n,e,h,b,256,
                                           enable_fp_fusion=False)

    def reset():
        p.copy_(tree.uniform);reg.zero_();avg.zero_();counter.zero_()

    start=time.perf_counter();captured=None
    if graph:
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):step()
        torch.cuda.current_stream().wait_stream(stream);reset()
        captured=torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):step()
        reset()
    torch.cuda.synchronize();setup=time.perf_counter()-start
    def run(xx,yy,iters,timing=None):
        reset();r[0][:,0].copy_(xx);r[1][:,0].copy_(yy)
        start_run=time.perf_counter()
        for _ in range(iters):
            if captured is None:step()
            else:captured.replay()
        torch.cuda.synchronize();iteration_seconds=time.perf_counter()-start_run
        start_run=time.perf_counter();policy=tree.normalize_strategy(avg)
        result=tree.evaluate(policy,xx,yy)
        torch.cuda.synchronize()
        if timing is not None:timing.update(setup_seconds=0,update_seconds=iteration_seconds,evaluation_seconds=time.perf_counter()-start_run)
        result.update(policy=policy,updates=iters,sampled_policy=None)
        return result
    if cache is not None:cache[cache_key]=run
    result=run(x,y,updates,profile)
    if profile is not None:profile['setup_seconds']=setup
    return result
