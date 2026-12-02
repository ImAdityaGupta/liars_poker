"""Batched latent-game best-response values, with no regret mutation."""
import torch
import triton as tr
import triton.language as tl
from scripts.pbs_continuation_game_engine import _game_inputs


@tr.jit
def _outputs(Q,Ids,Nodes,V,L,N,H:tl.constexpr,ROWS,ACTOR:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);ok=i<ROWS*H
    row=i//H;hand=i%H;idx=tl.load(Ids+row,ok,0)
    node=tl.load(Nodes+idx%L,ok,0);batch=idx//L
    q0=tl.load(Q+i,ok,0);q1=tl.load(Q+ROWS*H+i,ok,0)
    q2=tl.load(Q+2*ROWS*H+i,ok,0);q3=tl.load(Q+3*ROWS*H+i,ok,0);q4=tl.load(Q+4*ROWS*H+i,ok,0)
    if ACTOR:value=tl.maximum(q0,tl.maximum(q1+q2,q3+q4))
    else:value=-q0+tl.maximum(-(q1+q3),-(q2+q4))
    tl.store(V+(batch*N+node)*H+hand,value,ok)


def br_leaves(e,reaches,seat,value):
    count,h,actor=len(e.tree.boundary),len(e.d),e.tree.actor
    for group,(ids,_,_) in enumerate(e.choice_leaf.groups):
        for begin in range(0,len(ids),e.leaf_rows):
            ii=ids[begin:begin+e.leaf_rows];n=len(ii)
            inp=e.response_workspace[0][:5*n*h].view(5,n,h)
            q=e.response_workspace[1][:5*n*h].view(5,n,h)
            _game_inputs[(tr.cdiv(n*h,256),)](reaches[actor],reaches[1-actor],e.choice_sum,e.choice_sum,
                e.response_sum,e.response_sum,ii,e.tree.boundary,e.counter,inp,count,e.tree.n,h,n,
                seat==actor,False,256,enable_fp_fusion=False)
            torch.bmm(inp,e.response_packed[group][0 if seat==actor else 1],out=q)
            _outputs[(tr.cdiv(n*h,256),)](q,ii,e.tree.boundary,value,count,e.tree.n,h,n,
                seat==actor,256,enable_fp_fusion=False)
