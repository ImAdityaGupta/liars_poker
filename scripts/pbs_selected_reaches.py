"""Exact reaches along selected four-action paths, without a dense forward pass.

The multiplication order for each seat matches LargeChoiceEngine.reaches:
start with its incoming prefix and multiply its two actions chronologically.
No chance weights or normalization are introduced here.
"""
from math import comb
import torch
import triton as tr
import triton.language as tl


@tr.jit
def _selected(P0,P1,X,Y,Batches,I0,I1,R0,R1,ROWS,H:tl.constexpr,E0:tl.constexpr,E1:tl.constexpr,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B);ok=i<ROWS*H
    row=i//H;hand=i%H;b=tl.load(Batches+row,ok,0)
    a00=tl.load(I0+row*2,ok,0);a01=tl.load(I0+row*2+1,ok,0)
    a10=tl.load(I1+row*2,ok,0);a11=tl.load(I1+row*2+1,ok,0)
    x=tl.load(X+b*H+hand,ok,0);y=tl.load(Y+b*H+hand,ok,0)
    x=x*tl.load(P0+(b*E0+a00)*H+hand,ok,0)
    x=x*tl.load(P0+(b*E0+a01)*H+hand,ok,0)
    y=y*tl.load(P1+(b*E1+a10)*H+hand,ok,0)
    y=y*tl.load(P1+(b*E1+a11)*H+hand,ok,0)
    tl.store(R0+i,x,ok);tl.store(R1+i,y,ok)


@torch.no_grad()
def selected_reaches(overlay,parent_index,parent,prefix):
    items=overlay.parent_items[parent_index]
    if not hasattr(overlay,'selected_paths'):overlay.selected_paths={}
    cached=overlay.selected_paths.get(parent_index)
    if cached is None or cached[0]!=len(items):
        tree=parent.tree
        if tree.base_depth!=4 or tree.actor!=0:raise ValueError('Selected path optimization requires the four-ply P1 suffix')
        remaining=tree.k-tree.last-1
        offsets=[sum(comb(remaining,j) for j in range(depth)) for depth in range(4)]
        nodes=[];within=[]
        for item in items:
            mask=int(item['history'])>>(tree.last+1)
            claims=[j for j in range(remaining) if mask>>j&1]
            if len(claims)!=4:raise ValueError('Selected frontier is not four raises below the prefix')
            nn=[];ww=[]
            for depth,claim in enumerate(claims):
                nn.append(offsets[depth]+sum(comb(c,j+1) for j,c in enumerate(claims[:depth])))
                ww.append(claim-(claims[depth-1] if depth else -1))
            nodes.append(nn);within.append(ww)
        n=torch.tensor(nodes,device=parent.d.device,dtype=torch.int64)
        w=torch.tensor(within,device=parent.d.device,dtype=torch.int64)
        local=tree.local[tree.offsets[n].long()+w]
        batches=torch.tensor([v['batch'] for v in items],device=parent.d.device,dtype=torch.int32)
        p0=local[:,::2].contiguous();p1=local[:,1::2].contiguous()
        out=[parent.d.new_empty(len(items),len(parent.d)) for _ in (0,1)]
        cached=(len(items),batches,p0,p1,out);overlay.selected_paths[parent_index]=cached
    count,batches,p0,p1,out=cached
    _selected[(tr.cdiv(count*len(parent.d),256),)](parent.p[0],parent.p[1],prefix[0],prefix[1],
        batches,p0,p1,out[0],out[1],count,len(parent.d),parent.p[0].shape[1],parent.p[1].shape[1],256,
        enable_fp_fusion=False)
    return out
