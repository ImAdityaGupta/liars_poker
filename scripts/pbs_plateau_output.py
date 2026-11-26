"""Frozen-data output constraints and saturation audit; no training mutation."""
import argparse
import fcntl
import json
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from scripts.pbs55_runtime import game55
from scripts.pbs_representation import make_model
from scripts.pbs55_query_learning import Replay
from scripts.pbs55_weighted_learning import hand_weights
from scripts.pbs_plateau_diagnostics import write_json, region


def actor_call_projection(values, call, posterior, actor):
    """Bound only the acting head; shift the other toward -1 to restore zero sum.

    This is a diagnostic candidate, not a safe-policy guarantee. It preserves
    each head's [-1,1] range and the acting head's exact-CALL lower bound.
    """
    rows = torch.arange(len(values), device=values.device)
    a, b = values[rows, actor], values[rows, 1-actor]
    pa, pb = posterior[rows, actor], posterior[rows, 1-actor]
    aa = torch.maximum(a, call[rows, actor])
    ma, mb = (aa*pa).sum(1, keepdim=True), (b*pb).sum(1, keepdim=True)
    ratio = ((1-ma)/(1+mb).clamp_min(1e-25)).clamp(0, 1)
    bb = -1+(b+1)*ratio
    result = values.clone()
    result[rows, actor], result[rows, 1-actor] = aa, bb
    return result


def main(a):
    out, source = Path(a.out), Path(a.source)
    assert (source/'PAUSE').exists()
    lock = Path('artifacts/pbs_dual_gpu.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.set_num_threads(1 if a.device=='cuda' else 4); torch.set_float32_matmul_precision('highest')
    state = torch.load(source/'checkpoint.pt', map_location='cpu', weights_only=False, mmap=True)
    replay = Replay(capacity=state['replay']['capacity'], recent=state['replay']['recent'])
    replay.load_state_dict(state['replay']); data = replay.data
    weights = replay.weights(state['active']['round'])
    d,t,c = game55(a.device)
    net = make_model(d,t,c,state['model_config'],state['model']).eval()
    n = len(weights); errors=torch.zeros(n,2,2); clipped_mass=torch.zeros(n,2)
    clipped_error=torch.zeros(n,2); bound_mass=torch.zeros(n); bound_deficit=torch.zeros(n)
    support=torch.zeros(n,2); max_zero_sum=0.; changed_rows=0
    started=time.perf_counter()
    with torch.no_grad():
        for start in range(0,n,1024):
            sl=slice(start,start+1024)
            x,y=data['x'][sl].to(d.device),data['y'][sl].to(d.device)
            last,actor=data['last'][sl].to(d.device),data['actor'][sl].to(d.device)
            feature=net.features(last,x,y,actor)
            raw=net.trunk(feature[0]); call=torch.stack(net.call_values(last,x,y,actor),1)
            posterior=torch.stack(hand_weights(d,x,y,floor=0),1)
            hand=torch.stack(hand_weights(d,x,y),1)
            pred=torch.stack(net.compose(raw,call[:,0],call[:,1],posterior[:,0],posterior[:,1]),1)
            projected=actor_call_projection(pred,call,posterior,actor)
            projected=torch.where((last>=0)[:,None,None],projected,pred)
            target=torch.stack((data['v0'][sl],data['v1'][sl]),1).to(d.device)
            # Exact pre-clamp values of bounded_heads for the existing signed residual model.
            assert net.raw_width==2*len(d) and not net.mean_head and net.kind!='rational'
            unbounded=raw.reshape(-1,2,len(d))+call
            shift=(unbounded*posterior).sum((1,2))[:,None,None]/2
            saturated=(unbounded-shift).abs()>=1
            for j,p in enumerate((pred,projected)):
                errors[sl,j]=((p-target).square()*hand).sum(2).cpu()
            clipped_mass[sl]=(saturated*hand).sum(2).cpu()
            clipped_error[sl]=((pred-target).square()*hand*saturated).sum(2).cpu()
            ix=torch.arange(len(x),device=d.device)
            shortfall=(call[ix,actor]-pred[ix,actor]).clamp_min(0)*(last>=0)[:,None]
            bound_mass[sl]=((shortfall>.01)*hand[ix,actor]).sum(1).cpu()
            bound_deficit[sl]=(shortfall*hand[ix,actor]).sum(1).cpu()
            support[sl]=(1/posterior.square().sum(2).clamp_min(1e-30)).cpu()
            changed_rows+=int((shortfall>.001).any(1).sum())
            z=(projected*posterior).sum((1,2)).abs().max()
            max_zero_sum=max(max_zero_sum,float(z))
            assert float(projected.abs().max())<=1.00001
            assert float(z)<1e-5
    masks={'all':torch.ones(n,dtype=torch.bool)}
    for name in ('early','middle','late3','late4'):
        masks[name]=torch.tensor([region(v)==name for v in data['last'].tolist()])
    for source_id in (0,1):masks[f'source{source_id}']=data['source']==source_id
    for name,mask in [('narrow',support.min(1).values<4),('broad',support.min(1).values>=4)]:masks[name]=mask
    summaries={}
    for name,mask in masks.items():
        item={}
        for split,m in [('train',~data['validation']),('validation',data['validation'])]:
            ix=mask&m
            if not bool(ix.any()):continue
            w=weights[ix];w=w/w.sum()
            e=(errors[ix]*w[:,None,None]).sum(0)
            ce=(clipped_error[ix]*w[:,None]).sum(0)
            item[split]=dict(rows=int(ix.sum()),original_seat_rmse=e[0].sqrt().tolist(),
                projected_seat_rmse=e[1].sqrt().tolist(),clipped_hand_mass=(clipped_mass[ix]*w[:,None]).sum(0).tolist(),
                fraction_squared_error_at_clipped_heads=(ce/e[0].clamp_min(1e-20)).tolist(),
                call_deficit=float((bound_deficit[ix]*w).sum()),call_deficit_mass_001=float((bound_mass[ix]*w).sum()))
        summaries[name]=item
    write_json(out/'output_audit.json',dict(round=state['active']['round'],groups=summaries,
        seconds=time.perf_counter()-started,maximum_projected_zero_sum_error=max_zero_sum,
        caveat='Stored-label scores only. CALL projection is a candidate transform, not a policy-strength or safety guarantee.'))
    print(json.dumps(dict(seconds=time.perf_counter()-started,all=summaries['all'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--out',required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    main(p.parse_args())
