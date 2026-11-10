"""Parity and equal-stream throughput tuning for the R/rho tensor evaluator."""
import argparse
import gc
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.cfr69_r_tensor_eval import RTensorEvaluator,counter_uniforms
from scripts.cfr69_r_policy import make_responder
from scripts.cfr69_four_storage import save_json

def score_trajectory(ref,hand,seat,draws):
    hid=0
    for depth in range(ref.k+1):
        reach=ref._reach(hid,seat);belief=ref.blockers[hand]*reach;mass=belief.sum()
        if depth%2==seat:
            action=ref._choice(hid,hand,seat)
            if action<0:return ref._win(hid,hand,seat,seat,reach)/mass
        else:
            ref._fetch([hid]);p=ref._probs(hid);actions=ref._actions(hid)
            cols=[int(a)+1 for a in actions]
            masses=belief@p[:,cols];cum=masses.cumsum()
            ix=min(int(np.searchsorted(cum,draws[depth]*cum[-1],side='right')),len(actions)-1)
            action=actions[ix]
            if action<0:return ref._win(hid,hand,seat,1-seat,reach*p[:,cols[ix]])/masses[ix]
        hid|=1<<int(action)
    raise RuntimeError('Invalid horizon')

def parity(gpu,early=None):
    ref=make_responder(gpu.target)
    np.testing.assert_allclose(gpu.blockers[0].cpu(),ref.blockers,rtol=1e-12)
    original=ref._choice
    def choice(hid,hand,seat):
        if early is not None:
            if hid==0:return int(early['opening'][hand])
            if hid.bit_count()==2:
                c,r=[i for i in range(gpu.k) if hid>>i&1]
                return int(early['response'][c,r,hand])
        return int(ref.depth_one_choices_many([hid],[hand],seat)[0])
    ref._choice=choice
    draws=counter_uniforms(8271,0,128,gpu.k+2,0)
    hands=np.searchsorted(gpu.hand_cdf[0].cpu().numpy(),draws[:,0])
    got=gpu.play_draws(hands,draws[:,1:],0)
    expected=np.array([score_trajectory(ref,int(h),0,u) for h,u in zip(hands,draws[:,1:])])
    error=float(np.max(np.abs(got-expected)))
    np.testing.assert_allclose(got,expected,atol=2e-6,rtol=0)
    # Explicitly cover all three policy branches, including less common deep histories.
    rng=np.random.default_rng(712)
    prob_error=0.
    for depth in (1,3,5,9):
        claims=np.array([np.sort(rng.choice(gpu.k,depth,replace=False)) for _ in range(8)])
        history=torch.zeros((len(claims),gpu.k),device='cuda')
        history.scatter_(1,torch.as_tensor(claims,device='cuda'),1)
        hids=[sum(1<<int(c) for c in row) for row in claims]
        ref._fetch(hids)
        p=gpu.probabilities(history,1).cpu().numpy()
        q=np.stack([ref._probs(h) for h in hids])
        prob_error=max(prob_error,float(np.max(np.abs(p-q))))
        np.testing.assert_allclose(p,q,atol=2e-6,rtol=1e-5)
    ref._choice=original
    return dict(trajectories=128,max_score_error=error,max_policy_probability_error=prob_error)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--suffix',required=True);ap.add_argument('--snapshot',required=True)
    ap.add_argument('--early');ap.add_argument('--out',required=True);a=ap.parse_args()
    torch.set_num_threads(1);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    gpu=RTensorEvaluator(a.suffix,a.snapshot)
    result=dict(direct_parity=parity(gpu),sweep=[])
    if a.early:
        with np.load(a.early) as data:early={k:data[k] for k in ('opening','response')}
        gpu.early={k:torch.as_tensor(v.astype(np.int64),device='cuda') for k,v in early.items()}
        result['optimized_parity']=parity(gpu,early)
    gpu.early=None
    reference=gpu.score(512,seed=91,batch=128)
    np.testing.assert_allclose(gpu.score(512,seed=91,batch=512),reference,atol=2e-6,rtol=0)
    result['batch_invariance_max_error']=float(np.max(np.abs(gpu.score(512,seed=91,batch=256)-reference)))
    save_json(out/'benchmark.json',result);print(json.dumps(result),flush=True)
    def measure(batch,rows,parent):
        gpu.inference_rows=rows;gpu.parent_chunk=parent
        gc.collect();torch.cuda.empty_cache()
        item=dict(batch=batch,inference_rows=rows,parent_chunk=parent)
        try:
            gpu.score(128,batch=128);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            t=time.perf_counter();values=gpu.score(max(32768,batch),seed=67,batch=batch);torch.cuda.synchronize()
            elapsed=time.perf_counter()-t
            item.update(status='ok',games=len(values),seconds=elapsed,games_per_second=len(values)/elapsed,
                        peak_gib=torch.cuda.max_memory_allocated()/2**30)
        except torch.cuda.OutOfMemoryError:item['status']='oom'
        result['sweep'].append(item);save_json(out/'benchmark.json',result);print(json.dumps(item),flush=True)
        return item
    for batch in (2048,8192,16384,32768,65536):measure(batch,65536,128)
    best=max((r for r in result['sweep'] if r['status']=='ok'),key=lambda r:r['games_per_second'])
    for rows in (16384,131072):measure(best['batch'],rows,128)
    best=max((r for r in result['sweep'] if r['status']=='ok'),key=lambda r:r['games_per_second'])
    for parent in (32,256,512):measure(best['batch'],best['inference_rows'],parent)
    best=max((r for r in result['sweep'] if r['status']=='ok' and r['peak_gib']<29),key=lambda r:r['games_per_second'])
    result['selected']={k:best[k] for k in ('batch','inference_rows','parent_chunk')}
    save_json(out/'benchmark.json',result)

if __name__=='__main__':main()
