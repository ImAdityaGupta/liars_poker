"""Construct an early-play + actual-D1 attacker, then score independently.

Atomic per-leaf/per-trajectory records make this resumable without rebuilding
the defender opening. This process never resumes the paused evaluation queue;
the finite campaign owner does that only after all four panels complete.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
import numpy as np
import torch
from scripts.control_pbs_leaf_study import atomic,utc
from scripts.benchmark_pbs_cached_opening_attack import load,FIVE
from scripts.run_pbs_five_search import setup
from scripts.pbs_sog_committed import CommittedPolicy
from scripts.pbs_sog_fast_choice import FastExplicitChoiceSearch
from scripts.benchmark_pbs_continuation_runtime import FastTransferSearch
from scripts.pbs_sog_stable_d1 import StableActualD1
from scripts.pbs_continuation_opening_attack import ContinuationOpeningAttack,rollout_vectors
from scripts.run_pbs_sog import stats

OUT=FIVE/'continuation_attack'
PLANS={'C4':'opening4ply_plus1m','C2':'opening4ply'}
PANEL_FOLDER=None


def event(**r):
    r.update(utc=utc());OUT.mkdir(parents=True,exist_ok=True)
    # Two workers may publish at once; never share their temporary filename.
    tmp=OUT/f'status.{os.getpid()}.tmp';tmp.write_text(json.dumps(r));tmp.replace(OUT/'status.json')
    if PANEL_FOLDER is not None:atomic(PANEL_FOLDER/'status.json',r)
    print(json.dumps(r),flush=True)


def save_pt(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');torch.save(data,tmp);tmp.replace(path)


@torch.no_grad()
def main(a):
    global PANEL_FOLDER
    torch.set_num_threads(4)
    folder=OUT/(a.tag+'_' if a.tag else '')/f'{a.candidate}_p{a.defender+1}'
    folder.mkdir(parents=True,exist_ok=True)
    PANEL_FOLDER=folder
    context=dict(candidate=a.candidate,defender=a.defender)
    event(stage='loading',**context)
    started=time.perf_counter();d,t,c,net=setup()
    import scripts.benchmark_pbs_cached_opening_attack as loader
    loader.log=lambda **row:event(**dict(context,**row))
    plan=load(FIVE/'openings'/PLANS[a.candidate],full=True)
    spec=dict(candidate=a.candidate,defender=a.defender,leaves=a.leaves,rollouts=a.rollouts,
              passes=a.passes,explore=a.explore,batch=a.batch,train_seed=2413000,score_seed=2419000,
              defender_fingerprint=json.loads((FIVE/'openings'/PLANS[a.candidate]/'complete.json').read_text())['metadata_sha256'],
              algorithm='attacker-turn D1 handoffs; sparse actual CF continuations; pure prefix backward optimization; v3')
    path=folder/'manifest.json'
    if path.exists():assert json.loads(path.read_text())==spec,'Construction settings changed in an existing run'
    else:atomic(path,spec)
    engine=ContinuationOpeningAttack(plan,d,t,a.defender,chunk=a.chunk,handoff=True)
    engine.backward()
    target=CommittedPolicy(FastTransferSearch(d,t,net,updates=512,extra_edges=4096),a.defender,plan.block(a.defender),max_blocks=512)
    d1=StableActualD1(target);d1.exact_d1_call_ties=True
    players=[None,None];players[a.defender]=target;players[1-a.defender]=d1
    event(stage='ready',load_seconds=time.perf_counter()-started,**context)
    for stage in range(a.passes):
        selection=folder/f'selection_{stage}.json'
        if selection.exists():histories=json.loads(selection.read_text())['histories']
        else:
            mass,own=engine.distribution(explore=a.explore)
            order=np.argsort(-mass);histories=[]
            # Reach with an epsilon component admits potential raising deviations
            # into uncovered defender nodes, rather than forbidding them forever.
            for i in order:
                node=int(engine.boundary[int(i)])
                if mass[i]<=1e-15:break
                if node in engine.patches:continue
                histories.append(engine.masks[node])
                if len(histories)>=a.leaves:break
            atomic(selection,dict(histories=histories,explore=a.explore,total_frontier_mass=float(mass.sum())))
            del own,mass
        for i,h in enumerate(histories):
            node=plan.index[int(h)];path=folder/'leaves'/f'{h:x}.pt'
            if path.exists():rec=torch.load(path,weights_only=False)
            else:
                begin=time.perf_counter();solves=target.solves
                event(stage='continuations',pass_index=stage,completed=i,requested=len(histories),history=str(h),**context)
                joint=engine.joint(node)
                seed=spec['train_seed']+a.defender*100003+(int(h)%1000000007)
                samples=rollout_vectors(d,t,players,int(h),joint,1-a.defender,np.random.default_rng(seed),a.rollouts,batch=a.batch)
                marginal=joint.sum(1 if 1-a.defender==0 else 0).cpu()
                conditional=samples.mean(0)/marginal.clamp_min(1e-300)
                # Bounds only affect the constructed attacker, never its held-out score.
                values=conditional.clamp(0,1)
                rec=dict(history=int(h),values=values,marginal=marginal,samples=samples,
                         seconds=time.perf_counter()-begin,new_solves=target.solves-solves,seed=seed,
                         certain_call_skips=getattr(d1,'certain_call_skips',0))
                save_pt(path,rec)
            engine.patch(h,rec['values'])
            event(stage='continuations',pass_index=stage,completed=i+1,requested=len(histories),
                  last_seconds=rec['seconds'],new_solves=rec['new_solves'],**context)
        predicted=engine.backward()
        save_pt(folder/f'attacker_stage{stage}.pt',dict(**engine.exported(),predicted_attacker_win=predicted))
        event(stage='opening_optimized',pass_index=stage,patched=len(engine.patches),predicted_defender_win=1-predicted,**context)
    # Freeze construction BEFORE scoring. The leaf estimates need not be exact:
    # their held-out correction is unbiased, even after selecting an attacker.
    if (folder/'freeze.json').exists():
        # Never reconstruct or overwrite a policy whose independent scoring
        # has begun: even a harmless numerical tie must not change the target.
        saved=torch.load(folder/'attacker.pt',weights_only=False,map_location='cpu')
        engine.actions.zero_()
        ids=torch.tensor([plan.index[int(h)] for h in saved['histories']],device=d.device)
        engine.actions[ids]=saved['actions'].to(d.device)
    else:
        saved=engine.exported();save_pt(folder/'attacker.pt',saved)
    digest=hashlib.sha256(saved['actions'].numpy().tobytes()+json.dumps(saved['histories']).encode()).hexdigest()
    reference=engine.backward(fixed_actions=engine.actions,call_reference=True)
    mass,own=engine.distribution();total=float(mass.sum())
    assert 0<=total<=1+2e-6
    active=np.flatnonzero(mass>0);prob=mass[active]/mass[active].sum() if total else np.array([])
    # Keep only reached frontier rows on CPU; this also keeps scoring memory low.
    ids=engine.boundary[torch.as_tensor(active,device=d.device)].cpu().tolist()
    own=own[active]
    if (folder/'freeze.json').exists():
        prior=json.loads((folder/'freeze.json').read_text())
        assert prior.get('attacker_sha256')==digest,'Frozen attacker changed while resuming scoring'
        assert abs(prior['reference_attacker_win']-reference)<3e-7
        reference=prior['reference_attacker_win']
    atomic(folder/'freeze.json',dict(attacker_sha256=digest,reference_attacker_win=reference,frontier_probability=total,
        reached_frontiers=len(active),patched_frontiers=len(engine.patches),utc=utc(),construction_seconds=time.perf_counter()-started))
    rows=[]
    for path in sorted((folder/'records').glob('*.json')):rows.append(json.loads(path.read_text()))
    assert [r['index'] for r in rows]==list(range(len(rows)))
    for i in range(len(rows),a.games):
        begin=time.perf_counter();solves=target.solves
        seed=spec['score_seed']+a.defender*1000003+i*1009
        rr=np.random.default_rng(seed)
        if total:
            jidx=int(rr.choice(len(active),p=prob));node=ids[jidx];h=engine.masks[node]
            joint=engine.joint(node,own[jidx]);last=h.bit_length()-1;actor=h.bit_count()%2
            call=t[:,:,last].double() if actor==1 else 1-t[:,:,last].double()
            if 1-a.defender==1:call=1-call
            call_value=float((joint*call).sum())
            event(stage='evaluation',completed=i,requested=a.games,history=str(h),frontier_probability=total,**context)
            sample=rollout_vectors(d,t,players,h,joint,1-a.defender,rr,1,batch=1)
            continuation=float(sample.sum())
            score=1-(reference+total*(continuation-call_value))
        else:h=0;continuation=call_value=0.;score=1-reference
        rec=dict(index=i,seed=seed,score=score,history=str(h),continuation=continuation,call=call_value,
                 seconds=time.perf_counter()-begin,new_solves=target.solves-solves)
        atomic(folder/'records'/f'{i:07d}.json',rec);rows.append(rec)
        result=dict(**context,stage='complete' if len(rows)==a.games else 'evaluation',
            requested=a.games,score=stats([r['score'] for r in rows]),frontier_probability=total,
            reference_defender_win=1-reference,seconds=sum(r['seconds'] for r in rows),
            new_solves=sum(r['new_solves'] for r in rows),utc=utc())
        result['curve']=[stats([r['score'] for r in rows[:n]]) for n in range(8,len(rows)+1,8)]
        if len(rows)%8:result['curve'].append(result['score'])
        atomic(folder/'result.json',result)
        event(completed=len(rows),**result)
    event(stage='complete',completed=len(rows),requested=a.games,**context)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--candidate',choices=list(PLANS),required=True)
    p.add_argument('--defender',type=int,choices=[0,1],required=True)
    p.add_argument('--leaves',type=int,default=64);p.add_argument('--rollouts',type=int,default=32)
    p.add_argument('--passes',type=int,default=2);p.add_argument('--explore',type=float,default=.2)
    p.add_argument('--games',type=int,default=1024);p.add_argument('--batch',type=int,default=32)
    p.add_argument('--chunk',type=int,default=65536);p.add_argument('--tag',default='')
    a=p.parse_args()
    try:main(a)
    except Exception:
        event(stage='failed',candidate=a.candidate,defender=a.defender,error=traceback.format_exc());raise
