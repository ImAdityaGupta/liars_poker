"""Fixed B-range Brown offsets. Raw leaf tables and terminal CALL remain untouched."""
from itertools import combinations
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from liars_poker.training.average_policy_refit import atomic_json, utc


def input_manifest(blueprint, table, extras):
    files = sorted(Path(blueprint).glob('*')) + [Path(table)/'values.npy',
        Path(table)/'hand_pairs.npy', Path(table)/'public_indices.npy'] + list(extras)
    return dict(version=1, reference='B chance * opening * first response; normalized per P2 hand',
        units='P1 utility, win +1 loss -1', corrected_columns=list(range(2, 2+len(extras))),
        min_counterfactual_mass=1e-30,
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        inputs=[dict(path=str(p.resolve()), bytes=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns)
                for p in files if p.is_file()])


@torch.inference_mode()
def prepare_offsets(solver, blueprint, table, extras, cache):
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    manifest=input_manifest(blueprint,table,extras)
    complete=cache/'complete.json'; target=cache/'offsets.npy'
    shape=(52394,solver.n,solver.menu_options-1)
    if complete.exists():
        saved=json.loads(complete.read_text())
        if saved['manifest'] != manifest:
            raise ValueError('Brown offset cache input identity changed; use a new cache directory')
        offsets=np.load(target)
        if offsets.shape!=shape or not np.isfinite(offsets).all():
            raise ValueError('Invalid Brown offsets')
        return torch.as_tensor(offsets,device='cuda')
    start=time.perf_counter()
    offsets=torch.zeros(shape,device='cuda')
    pairs=torch.as_tensor(solver.pairs.astype(np.int64),device='cuda')
    x,y=pairs.T;chance=torch.as_tensor(solver.pair_weights,device='cuda',dtype=torch.float64)
    public=torch.as_tensor(list(combinations(range(solver.k),3)),device='cuda')
    assert torch.equal(solver.public3[public[:,0],public[:,1],public[:,2]].long(),
                       torch.arange(52394,device='cuda'))
    # Float64 weights/reductions make the reference mean calculation insensitive
    # to scatter summation error. Leaf data remain the original float16 values.
    zero=0;mass_min=float('inf');error=0.;checked=[]
    for at in range(0,len(public),128):
        block=public[at:at+128];c,r,a=block.T
        response=solver.response_public[c,r].long()
        w=chance[None,:]*solver.open_fallback[x[None,:],c[:,None]].double()
        w*=solver.response_fallback[response[:,None]*solver.n+x[None,:],a[:,None]+1].double()
        index=y[None,:].expand(len(block),-1)
        den=torch.zeros((len(block),solver.n),device='cuda',dtype=torch.float64)
        den.scatter_add_(1,index,w)
        zero+=int((den<=1e-30).sum());mass_min=min(mass_min,float(den.min()))
        block_values=solver.leaf[at:at+len(block)]
        ref=block_values[:,:,0].double()
        for col in range(2,shape[-1]):
            diff=ref-block_values[:,:,col].double()
            num=torch.zeros_like(den);num.scatter_add_(1,index,w*diff)
            delta=torch.where(den>1e-30,(num/den.clamp_min(1e-30)).clamp_min(0),0)
            offsets[at:at+len(block),:,col]=delta.float()
            # Check the defining identity after float32 storage.
            actual=(num-den*offsets[at:at+len(block),:,col].double())/den.clamp_min(1e-30)
            expected=torch.minimum(num/den.clamp_min(1e-30),torch.zeros_like(den))
            error=max(error,float((actual-expected).abs().max()))
        if at in (0,128,256):
            # Independent CPU weighted dot product for selected nontrivial infosets.
            for row in (0,min(7,len(block)-1)):
                hand=17;col=shape[-1]-1;sel=(y==hand)
                cw=w[row,sel].cpu().numpy();dv=(ref[row,sel]-block_values[row,sel,col].double()).cpu().numpy()
                expected=max(0,float(np.dot(cw,dv)/cw.sum())) if cw.sum()>1e-30 else 0.
                found=float(offsets[at+row,hand,col]);assert abs(found-expected)<3e-7
                checked.append(dict(public=at+row,hand=hand,column=col,expected=expected,actual=found))
        if at%1024==0:
            atomic_json(cache/'progress.json',dict(status='calibrating',histories=at+len(block),total=52394,
                seconds=time.perf_counter()-start,utc=utc()))
    assert error<5e-7 and torch.isfinite(offsets).all() and (offsets>=0).all()
    assert torch.count_nonzero(offsets[:,:,:2])==0
    # Toy example in native +/-1 utility: B=[.2,-.2], R=[-.4,0].
    b=torch.tensor([.2,-.2],device='cuda');r=torch.tensor([-.4,0.],device='cuda')
    d=(b-r).mean().clamp_min(0);torch.testing.assert_close(d,torch.tensor(.2,device='cuda'))
    torch.testing.assert_close((r+d).mean(),b.mean())
    torch.testing.assert_close((r+d).diff(),r.diff())
    temp=cache/'offsets.tmp.npy';np.save(temp,offsets.cpu().numpy());temp.replace(target)
    stats=dict(manifest=manifest,shape=list(shape),seconds=time.perf_counter()-start,
        zero_reference_rows=zero,min_counterfactual_mass=mass_min,max_calibration_error=error,
        mean_delta_by_column=offsets.mean((0,1)).cpu().tolist(),max_delta=float(offsets.max()),
        independent_cpu_checks=checked,utc=utc())
    atomic_json(complete,stats);atomic_json(cache/'progress.json',dict(status='complete',**stats))
    return offsets
