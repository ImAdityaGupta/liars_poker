"""Saved-column optimization, followed by paired independent whole-game replays."""
import argparse
import gc
import json
from pathlib import Path
import sys
import time

REPO=Path(__file__).resolve().parents[1];sys.path.insert(0,str(REPO))
import numpy as np
import torch
from scripts.showdown_four_meta_core import Game,load,Columns,D1Oracle,write_json,read_json
from scripts.showdown_fixed_target_backward import solve_p2,export_attacker
from liars_poker.eval.gpu_sampled_best_response import counter_uniforms

NAMES=('backward','direct_d1','cfr')


@torch.inference_mode()
def replay(g,cfr,oracle,result,draws,method):
    """P1 target wins; same hands/action uniforms for all three methods."""
    seat=1;count=len(draws);device=g.device
    hand=torch.searchsorted(g.hand_cdf[seat],torch.as_tensor(draws[:,0].copy(),device=device))
    history=torch.zeros((count,g.k),device=device)
    belief=g.blockers[seat][hand].clone();belief/=belief.sum(1,keepdim=True)
    ids=torch.arange(count,device=device);out=torch.empty(count,device=device,dtype=torch.float64)
    u=torch.as_tensor(draws[:,1:],device=device)
    for depth in range(g.k+1):
        if not len(ids):break
        actor=depth%2
        if actor==1:
            if depth<4:
                if method=='cfr':
                    p=cfr.actual_probs(history,hand,1).double();cdf=p.cumsum(1)
                    action=(cdf<=u[ids,depth,None]*cdf[:,-1:]).sum(1).clamp_max(g.k)
                else:
                    claims=torch.where(history.bool(),g.indices,g.k).sort(1).values[:,:depth]
                    key=('actions' if method=='backward' else 'direct')+str(depth)
                    action=result[key][g.hid(claims),hand].long()
            else:action=oracle.actions(history,hand)
        else:
            unique,inv=torch.unique(history,dim=0,return_inverse=True)
            p=g.probabilities(unique,0)[inv].double();p/=p.sum(-1,keepdim=True)
            masses=(p*belief[:,:,None]).sum(1);cdf=masses.cumsum(1)
            action=(cdf<=u[ids,depth,None]*cdf[:,-1:]).sum(1).clamp_max(g.k)
            belief*=p.gather(2,action[:,None,None].expand(-1,p.shape[1],1)).squeeze(2)
            belief/=belief.sum(1,keepdim=True)
        call=action==0
        if call.any():
            truth=g.truth[seat][hand[call]].gather(2,g.last(history[call])[:,None,None].expand(-1,belief.shape[1],1)).squeeze(2)
            out[ids[call]]=1-(belief[call]*(1-truth if actor==seat else truth)).sum(1)
        keep=~call
        ids,hand,history,belief,action=(v[keep] for v in (ids,hand,history,belief,action))
        if len(ids):history[torch.arange(len(ids),device=device),action-1]=1
    if len(ids):raise RuntimeError('Replay did not terminate')
    return out.cpu().numpy()


def stats(v):
    mean=float(v.mean());half=float(v.std(ddof=1)/np.sqrt(len(v))*1.96)
    return dict(mean=mean,low=mean-half,high=mean+half,games=len(v))


def run(root,out,games,batch):
    target=root/'solves/p1_03/policy_02000';old=root/'solves/attack_p1_03/policy_01000'
    column=root/'columns/d1_p1_03';meta=read_json(column/'manifest.json')
    assert meta['complete'] and meta['target']==0 and Path(meta['target_policy'])==target
    out.mkdir(parents=True,exist_ok=True);started=time.time()
    def progress(row):
        row.update(updated=time.time(),elapsed_s=time.time()-started)
        write_json(out/'progress.json',row)
        print(json.dumps(row),flush=True)
    progress(dict(stage='loading_target_and_column'))
    g=Game(load(target));cfr=Game(load(old))
    if not (out/'backward.pt').exists():
        store=Columns(g,[column]);assert store.stage_single_column(),'Single column must fit GPU'
        begin=time.perf_counter()
        result=solve_p2(g,store.gpu_values,cfr,batch=256,leaf_batch=2048,progress=progress)
        for key,value in list(result.items()):
            if isinstance(value,np.ndarray):result[key]=torch.as_tensor(value)
        torch.save(result,out/'backward.pt')
        export_attacker(g,result,target,out/'policy')
        write_json(out/'table_results.json',dict(target=str(target),column=str(column),
            p1_win_rates={name:float((1-result['utility'][i])/2) for i,name in enumerate(NAMES)},
            solve_seconds=time.perf_counter()-begin,definition='Exact expectation on saved estimated leaves; not fresh game performance'))
        store.close();del store;gc.collect();torch.cuda.empty_cache()
    result=torch.load(out/'backward.pt',map_location='cpu',weights_only=True)
    for key in ('actions1','actions3','direct1','direct3'):result[key]=result[key].to(g.device)
    oracle=D1Oracle(g.policy,1,public_batch=4096,child_batch=8192)
    # Check stored direct decisions against independently queried live D1 choices.
    rng=np.random.default_rng(2026110202)
    for depth,key in ((1,'direct1'),(3,'direct3')):
        from scripts.showdown_four_meta_core import public_histories
        hist=public_histories(g.k,depth);idx=rng.choice(len(hist),min(128,len(hist)),replace=False)
        claims=torch.as_tensor(hist[idx],device=g.device,dtype=torch.long)
        live=oracle.compute(g.history(claims))
        saved=result[key][torch.as_tensor(idx,device=g.device)].long()
        # At zero-reach histories all policies are irrelevant; test only reached hands.
        reach=torch.ones((len(idx),len(g.hands[0])),device=g.device,dtype=torch.float64)
        for d in range(0,depth,2):
            p=g.probabilities(g.history(claims[:,:d]),0)
            reach*=p.gather(2,(claims[:,d]+1)[:,None,None].expand(-1,p.shape[1],1)).squeeze(2)
        reachable=torch.einsum('by,xy->bx',reach,g.blockers[1])>0
        assert torch.equal(live[reachable],saved[reachable]),'Saved/live direct D1 mismatch'
    seed=2026110203
    blocks=sorted(out.glob('scores_*.npz'));done=sum(np.load(p)['scores'].shape[0] for p in blocks)
    while done<games:
        n=min(batch,games-done);draws=counter_uniforms(seed,done,n,g.k+2,1)
        values=np.column_stack([replay(g,cfr,oracle,result,draws,name) for name in NAMES])
        assert np.isfinite(values).all() and values.min()>=-1e-8 and values.max()<=1+1e-8
        np.savez_compressed(out/f'scores_{done:09d}.npz',scores=values)
        done+=n
        progress(dict(stage='fresh_paired_evaluation',done=done,total=games,batch=batch,seed=seed))
    values=np.concatenate([np.load(p)['scores'] for p in sorted(out.glob('scores_*.npz'))])
    summary=dict(games=len(values),seed=seed,target=str(target),scores={name:stats(values[:,i]) for i,name in enumerate(NAMES)},
        paired_differences={f'{NAMES[i]}_minus_{NAMES[j]}':stats(values[:,i]-values[:,j]) for i,j in ((0,1),(0,2),(2,1))},
        table=read_json(out/'table_results.json'),seconds=time.time()-started,
        interpretation='All rates are P1 target wins. Lower is a stronger P2 attacker. CIs cover fresh-game sampling only.')
    write_json(out/'summary.json',summary);progress(dict(stage='complete',summary=summary))


def main():
    import fcntl
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--games',type=int,default=1048576);p.add_argument('--batch',type=int,default=8192);a=p.parse_args()
    torch.set_num_threads(1)
    with (a.root/'rotation_owner.lock').open('a') as outer,(a.root/'owner.lock').open('a') as inner,(a.root.parent/'showdown_rank6_rotation_20261028/owner.lock').open('a') as gpu:
        for lock in (outer,inner,gpu):fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(a.root,a.output,a.games,a.batch)


if __name__=='__main__':main()
