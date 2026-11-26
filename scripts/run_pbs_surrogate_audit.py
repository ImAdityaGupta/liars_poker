"""Small, read-only calibration of prefix-matched cheap D1 attackers."""
import argparse
import gc
import io
import json
import os
from pathlib import Path
import sqlite3
import sys
import time
import zlib
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts.pbs55_runtime import Opponent55
from scripts.pbs_surrogate_attacker import SurrogatePopulation,load_opening_mean
from scripts.pbs_block_response_service import BlockD1
from scripts.run_pbs30 import atomic_json
from liars_poker.eval.gpu_sampled_best_response import TensorD1Evaluator

SOURCE=Path('artifacts/pbs_own_d1_20261119')
OUT=Path('artifacts/pbs_surrogate_20261120')


def event(**v):
    v.update(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),running=True)
    OUT.mkdir(exist_ok=True,parents=True);atomic_json(OUT/'status.json',v)
    atomic_json(SOURCE/'optimization_status.json',dict(v,kind='cheap_attacker_study'))
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)


def open_db(tag,seat):
    path=SOURCE/tag/f'queries_p{seat+1}.sqlite'
    return sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)


def read(db,kind,h):
    row=db.execute('SELECT data FROM block_arrays WHERE kind=? AND hid=?',(kind,hex(h))).fetchone()
    if row is None:return None
    with np.load(io.BytesIO(zlib.decompress(row[0])),allow_pickle=False) as z:return tuple(z[k].copy() for k in sorted(z.files))


def summary(x):
    x=np.asarray(x);m=float(x.mean());se=float(x.std(ddof=1)/np.sqrt(len(x))) if len(x)>1 else 0.
    return dict(n=len(x),mean=m,ci95=[m-1.96*se,m+1.96*se])


def attacker_reach(db,h,defender_seat,hands):
    own=np.ones(hands);prefix=0
    for ply,claim in enumerate(i for i in range(h.bit_length()) if h>>i&1):
        if ply%2!=defender_seat:
            prior=read(db,'decision',prefix)
            if prior is None:return None
            own*=prior[0]==claim+1
        prefix|=1<<claim
    return own


def parity(d,t,hybrid,evaluator):
    result=[]
    for seat in (0,1):
        pop=SurrogatePopulation(d,t,hybrid,seat);attack=BlockD1(pop)
        hs=[sum(1<<c for c in cs) for cs in ((),(0,),(2,12),(2,12,23),(2,12,23,35),(2,12,23,35,48)) if len(cs)%2!=seat]
        attack.choices(hs)
        for h in hs:
            mass=d.double()*torch.as_tensor(pop.reaches[h],device=d.device)[None];mass/=mass.sum(1,keepdim=True)
            histories=torch.tensor([[(h>>i)&1 for i in range(69)]],device=d.device,dtype=torch.float32).repeat(len(d),1)
            q=evaluator.action_values(histories,torch.arange(len(d),device=d.device),mass,1-seat).cpu().numpy()
            mask=np.isfinite(q);err=float(np.abs(q[mask]-attack.q[h][mask]).max())
            assert err<2e-6,(h,seat,err)
            result.append(dict(seat=seat,history=str(h),max_q_error=err))
    atomic_json(OUT/'hybrid_q_parity.json',dict(passed=True,rows=result));event(kind='hybrid_q_parity_passed',max_error=max(r['max_q_error'] for r in result))


def audit(d,t,hybrid,tags,reply_updates=0):
    name='cached_query_audit' if not reply_updates else f'short_model_T{reply_updates}_audit'
    if reply_updates:
        from scripts.pbs_ragged_reply import ShortReplySuffix
        from scripts.pbs_half_call_baseline import HalfCallValue
        from scripts.pbs55_runtime import game55
        _,_,counts=game55(d.device);net=HalfCallValue(d,t,counts).eval();net.zero_residual=True
    allrows=[]
    for tag in tags:
        start=time.perf_counter();event(kind='loading_opening_mean',target=tag)
        topology,mean,meta=load_opening_mean(SOURCE/'preserved_openings'/tag)
        event(kind='opening_mean_loaded',target=tag,seconds=time.perf_counter()-start)
        for seat in (0,1):
            db=open_db(tag,seat);histories=[int(r[0],16) for r in db.execute("SELECT hid FROM block_arrays WHERE kind='decision'")]
            histories.sort(key=lambda h:(h.bit_count(),h))
            if reply_updates:
                suffix=ShortReplySuffix(d,t,net,hybrid,topology,mean,updates=reply_updates)
            else:suffix=hybrid
            pop=SurrogatePopulation(d,t,suffix,seat,topology,mean);attack=BlockD1(pop)
            start=time.perf_counter()
            if reply_updates:
                attack.choices(histories)
                event(kind='short_model_prefetched',target=tag,seat=seat,seconds=time.perf_counter()-start,rows=suffix.rows,
                    setup_seconds=suffix.setup_seconds,solve_seconds=suffix.solve_seconds)
            for index,h in enumerate(histories):
                tick=time.perf_counter();chosen=attack.choices([h])[0];_,q=read(db,'decision',h)
                old=read(db,'behavior',h);reach=old[0] if old is not None else pop.reaches[h]
                w=(d.double().cpu().numpy()*reach[None]).sum(1);w/=max(w.sum(),1e-300)
                best=q.max(1);loss=best-q[np.arange(len(d)),chosen]
                eligible=w>0
                loss=np.where(eligible,loss,0)
                row=dict(target=tag,seat=seat,history=str(h),ply=h.bit_count(),last=h.bit_length()-1,
                    weighted_q_loss=float(w@loss),weighted_agreement=float(w@(loss<1e-6)),
                    worst_q_loss=float(loss.max()),seconds=time.perf_counter()-tick,
                    boundary=topology.route(0,h)[2] is not None,
                    max_reach_error=float(np.abs(reach-pop.reaches[h]).max()))
                own=attacker_reach(db,h,seat,len(d))
                if own is not None and (w*own).sum()>0:
                    wr=w*own;wr/=wr.sum();sq=attack.q[h]
                    row.update(reachable_hands=int((wr>0).sum()),reachable_q_loss=float(wr@loss),
                               reachable_agreement=float(wr@(loss<1e-6)),shortlists={})
                    for count in (1,2,4,8,16):
                        cols=np.argsort(sq,axis=1)[:,-count:]
                        if h:cols=np.concatenate((np.zeros((len(d),1),dtype=int),cols),1)
                        union=np.unique(cols[wr>0]);v=np.take_along_axis(q,cols,1).max(1)
                        row['shortlists'][str(count)]=dict(oracle_loss=float(wr@(best-v)),union_actions=len(union))
                row['chosen']=chosen.tolist()
                allrows.append(row)
                if index%20==0:event(kind='cached_query_audit',target=tag,seat=seat,completed=index+1,total=len(histories))
            atomic_json(OUT/(name+'.json'),dict(rows=allrows))
            event(kind='cached_query_audit_done',target=tag,seat=seat,count=len(histories),seconds=time.perf_counter()-start,
                mean_q_loss=float(np.mean([r['weighted_q_loss'] for r in allrows if r['target']==tag and r['seat']==seat])) if histories else None)
            db.close();del pop,attack,suffix;gc.collect();torch.cuda.empty_cache()
        del topology,mean,meta;gc.collect()
    atomic_json(OUT/(name+'.json'),dict(rows=allrows))


def calibrate(evaluator,games):
    # Reuse independent fixed counter streams; report batch timings separately.
    timings=[]
    for batch in (256,1024,4096):
        start=time.perf_counter();scores=evaluator.sample_scores(games=4096,seed=2011601,trajectory_batch_size=batch)
        elapsed=time.perf_counter()-start
        timings.append(dict(batch=batch,seconds=elapsed));event(kind='hybrid_batch_timing',**timings[-1])
        if batch==256:reference=scores
        else:assert np.max(np.abs(scores-reference))<1e-5,'Batch-dependent scoring'
    batch=min(timings,key=lambda x:x['seconds'])['batch']
    start=time.perf_counter();scores=evaluator.sample_scores(games=games,seed=2011602,trajectory_batch_size=batch)
    np.savez_compressed(OUT/'hybrid_calibration_scores.npz',scores=scores)
    result=dict(games_per_seat=games,seconds=time.perf_counter()-start,batch=batch,timings=timings,
        defender_p1=summary(1-scores[:,1]),defender_p2=summary(1-scores[:,0]),
        gap=summary(scores.sum(1)-1),method=evaluator.METHOD)
    atomic_json(OUT/'hybrid_calibration.json',result);event(kind='hybrid_calibration_complete',**result)


def main(a):
    if a.wait_pid:
        while Path(f'/proc/{a.wait_pid}').exists():time.sleep(5)
    OUT.mkdir(exist_ok=True,parents=True);d,t,c=setup();event(kind='loading_hybrid')
    hybrid=Opponent55('artifacts/reference_hybrid152k/average_policy');hybrid.policy.device=torch.device('cuda')
    evaluator=TensorD1Evaluator(hybrid.policy,inference_rows=65536,parent_chunk=16)
    parity(d,t,hybrid,evaluator)
    if a.mode in ('audit','both'):audit(d,t,hybrid,a.tags.split(','),a.reply_updates)
    if a.mode in ('calibrate','both'):calibrate(evaluator,a.games)
    event(kind='audit_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['audit','calibrate','both'],default='both')
    p.add_argument('--tags',default='HALF0,GSG,A011');p.add_argument('--games',type=int,default=65536)
    p.add_argument('--reply-updates',type=int,default=0);p.add_argument('--wait-pid',type=int)
    main(p.parse_args())
