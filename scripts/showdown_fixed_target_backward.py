"""Exact early P2 best response to a fixed P1 and a single estimated leaf table.

Values include chance and target-only reach. Hidden P1 hands are integrated BEFORE
maximization. At target nodes child counterfactual values already include that
target action's probability, so they are summed, not probability-weighted twice.
"""
import time
from math import comb
import numpy as np
import torch
from scripts.showdown_four_meta_core import public_histories, D1Oracle
from liars_poker.training.hybrid_prefix import PrefixLayout
from liars_poker.training.prefix_storage import load_prefix,save_prefix


@torch.inference_mode()
def solve_p2(g,leaves,cfr_game,direct=None,batch=256,leaf_batch=2048,progress=None):
    device=g.device;k=g.k;n=len(g.hands[1]);pairs=g.pairs
    assert leaves.shape==(comb(k,4),len(pairs))
    direct=direct or D1Oracle(g.policy,1).compute
    p0=g.probabilities(torch.zeros((1,k),device=device),0)[0].double()
    h2=torch.as_tensor(public_histories(k,2),device=device).long()
    p2=torch.cat([g.probabilities(g.history(c),0).double() for c in h2.split(batch)])
    h3=torch.as_tensor(public_histories(k,3),device=device).long()
    # [history, private P2 hand, method]; methods: optimum, directD1, CFR.
    v3=torch.zeros((len(h3),n,3),device=device,dtype=torch.float64)
    a3=torch.zeros((len(h3),n),device=device,dtype=torch.int16)
    d3=torch.zeros_like(a3)
    truth=(g.truth[0].double()*2-1)[pairs[:,0],pairs[:,1]]
    pair_h=pairs[:,1];start=time.perf_counter()

    def reduce_pairs(value):
        out=torch.zeros((len(value),n),device=device,dtype=torch.float64)
        return out.scatter_add_(1,pair_h[None].expand(len(value),-1),value)

    for lo in range(0,len(h3),batch):
        h=h3[lo:lo+batch];count=len(h);last=h[:,-1];parent=g.hid(h[:,:2])
        reach=(p0[pairs[:,0,None],h[:,0][None]+1].T *
               p2[parent[:,None],pairs[:,0][None],h[:,2,None]+1] * g.weights[None])
        q=torch.full((count,n,k+1),-torch.inf,device=device,dtype=torch.float64)
        q[:,:,0]=reduce_pairs(-truth[:,last].T*reach)
        row,claim=g.legal[last+1,1:].nonzero(as_tuple=True)
        for begin in range(0,len(row),leaf_batch):
            rr,cc=row[begin:begin+leaf_batch],claim[begin:begin+leaf_batch]
            child=torch.cat((h[rr],cc[:,None]),1);ids=g.hid(child)
            value=leaves[ids].double()
            q[rr,:,cc+1]=reduce_pairs(-value*reach[rr])
        v3[lo:lo+count,:,0],actions=q.max(-1)
        a3[lo:lo+count]=actions.to(torch.int16)
        reachable=reach.sum(1)>0
        da=torch.zeros((count,n),device=device,dtype=torch.long)
        if reachable.any():da[reachable]=direct(g.history(h[reachable]))
        d3[lo:lo+count]=da.to(torch.int16)
        v3[lo:lo+count,:,1]=q.gather(2,da[:,:,None]).squeeze(2)
        cp=cfr_game.probabilities(g.history(h),1).double()
        v3[lo:lo+count,:,2]=(q.masked_fill(~torch.isfinite(q),0)*cp).sum(-1)
        if progress:progress(dict(stage='backward_last_decision',done=lo+count,total=len(h3),seconds=time.perf_counter()-start))

    v2=torch.zeros((len(h2),n,3),device=device,dtype=torch.float64)
    # Sum P1 raises; reach in v3 already contains P1's raise probability.
    v2.index_add_(0,g.hid(h3[:,:2]),v3)
    for lo in range(0,len(h2),batch):
        h=h2[lo:lo+batch];count=len(h)
        reach=p0[pairs[:,0,None],h[:,0][None]+1].T*g.weights[None]
        # P1 calls: attacker P2 receives +truth of P2's last claim.
        value=reduce_pairs(truth[:,h[:,-1]].T*reach*p2[lo:lo+count,pairs[:,0],0])
        v2[lo:lo+count]+=value[:,:,None]
    v1=torch.zeros((k,n,3),device=device,dtype=torch.float64)
    a1=torch.zeros((k,n),device=device,dtype=torch.int16)
    d1=torch.zeros_like(a1)
    for c in range(k):
        q=torch.full((n,k+1,3),-torch.inf,device=device,dtype=torch.float64)
        reach=p0[pairs[:,0],c+1]*g.weights
        q[:,0,:]=reduce_pairs((-truth[:,c]*reach)[None])[0,:,None]
        mask=h2[:,0]==c
        q[:,h2[mask,1]+1,:]=v2[mask].permute(1,0,2)
        v1[c,:,0],actions=q[:,:,0].max(-1);a1[c]=actions.to(torch.int16)
        history=g.history(torch.tensor([[c]],device=device))
        da=direct(history)[0]
        d1[c]=da.to(torch.int16)
        v1[c,:,1]=q[torch.arange(n,device=device),da,1]
        cp=cfr_game.probabilities(history,1)[0].double()
        v1[c,:,2]=(q[:,:,2].masked_fill(~torch.isfinite(q[:,:,2]),0)*cp).sum(-1)
    utilities=v1.sum((0,1)).cpu().numpy()
    if utilities[0]+1e-9 < max(utilities[1:]):
        raise AssertionError('Backward solution did not dominate feasible policies on the table')
    return dict(utility=utilities,actions1=a1.cpu(),actions3=a3.cpu(),direct1=d1.cpu(),direct3=d3.cpu(),seconds=time.perf_counter()-start)


def export_attacker(g,result,target,destination):
    import os,shutil
    from pathlib import Path
    target,destination=Path(target),Path(destination);destination.mkdir(parents=True,exist_ok=True)
    state=load_prefix(target)
    for depth,key in ((1,'actions1'),(3,'actions3')):
        layout=PrefixLayout(g.policy.spec,depth,'cpu');hist=torch.tensor(public_histories(g.k,depth)).long()
        actions=result[key].long();width=g.k-hist[:,-1]
        local=torch.where(actions==0,0,actions-hist[:,-1,None]-1)
        assert ((local>=0)&(local<width[:,None])).all()
        indices=layout.starts[:,None]+torch.arange(layout.h)[None]*width[:,None]+local
        table=torch.zeros(layout.entries);table[indices]=1
        state['average'][depth]=table
    for name in ('metadata.json','blobs.npz'):
        if not (destination/name).exists():
            try:os.link(target/name,destination/name)
            except OSError:shutil.copyfile(target/name,destination/name)
    save_prefix(destination,state,store=destination.parent/'.policy_components')
