"""Finite GPU diagnostics before the next indefinite matrix-learning recipe."""
import argparse
import collections
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from scripts.benchmark_pbs_block_d1 import setup
from scripts import run_pbs_sog as old
from scripts.pbs_sog import SOGPolicy,PolicyBlock
from scripts.pbs_sog_learning_lab import model,FitData,diverse_rows
from scripts.pbs_sog_matrix_recipe import BudgetChoiceSearch,mix_saved_payoffs,RelativeMixedChoiceEngine
from scripts.pbs_sog_mixed_roots import MixedRootChoiceEngine
from scripts.pbs_sog_batched_teachers import mixed_teacher_batches
from scripts.pbs_sog_fast_choice import FastExplicitChoiceSearch
from scripts.pbs_sog_stable_d1 import StableActualD1
from scripts.pbs_sog_evaluation import play
from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
from scripts.pbs55_runtime import Opponent55
from scripts.screen_pbs_sog_matrix_fit import metric

LAB=Path('artifacts/pbs_sog_learning_lab_20261121')
STUDY=LAB/'matrix_recipe_screen_20261122'


def read_rows(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()] if path.exists() else []


def event(**v):
    v['utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())
    old.atomic(STUDY/'status.json',v)
    with (STUDY/'events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)


def cleanup():
    gc.collect();torch.cuda.empty_cache()


def load_model(d,t,c,a):
    state=torch.load(LAB/a.source,map_location='cpu',weights_only=False)
    net=model(d,t,c,'matrix_choice',state=state['model']);net.requires_grad_(False)
    if a.mix_previous:
        assert 'cycle' in state
        corrections=[state['model']['correction']]
        folder=(LAB/a.source).parent
        for i in range(1,a.mix_previous+1):
            prev=torch.load(folder/f'policy_{state["cycle"]-i:02d}.pt',map_location='cpu',weights_only=False)
            corrections.append(prev['model']['correction'])
        mix_saved_payoffs(net,corrections)
    return net,state


@torch.no_grad()
def score(a,d,t,c):
    out=STUDY/a.name;out.mkdir(exist_ok=True)
    net,state=load_model(d,t,c,a)
    digest=hashlib.sha256(net.correction.cpu().numpy().tobytes()).hexdigest()
    config=dict(source=a.source,matrix_sha256=digest,mix_previous=a.mix_previous,
                early_edges=a.early_edges,early_plies=a.early_plies,seed=a.seed,
                opening_updates=4096,later_updates=512,scorer='normalized_actual_D1')
    if (out/'config.json').exists():assert json.loads((out/'config.json').read_text())==config
    else:old.atomic(out/'config.json',config)
    if a.opening_from and not (out/'opening.pt').exists():
        source=STUDY/a.opening_from
        previous=json.loads((source/'config.json').read_text())
        keys=('matrix_sha256','mix_previous','early_edges','early_plies','opening_updates','later_updates','scorer')
        assert all(previous[k]==config[k] for k in keys),'Requested opening belongs to a different policy'
        import shutil
        shutil.copy2(source/'opening.pt',out/'opening.pt')
        old.atomic(out/'opening_provenance.json',dict(source=a.opening_from,validated_keys=keys))
    search=BudgetChoiceSearch(d,t,net,updates=512,early_extra_edges=a.early_edges,early_plies=a.early_plies,
        progress=lambda v:event(stage='search',candidate=a.name,**v))
    if (out/'opening.pt').exists():
        blocks=torch.load(out/'opening.pt',map_location='cpu',weights_only=False)
        event(stage='opening_reused',candidate=a.name,metrics=blocks[0].metrics)
    else:
        uniform=d.new_full((1,len(d)),1/len(d));q=search.solve(0,uniform,uniform,updates=4096)
        blocks=[PolicyBlock(q,s) for s in (0,1)];old.save(out/'opening.pt',blocks)
        event(stage='opening_saved',candidate=a.name,metrics=q.metrics)
        del q;cleanup()
    # Later search progress need not rewrite the global status at every update.
    search.progress=None
    hybrid=Opponent55('artifacts/reference_hybrid152k/average_policy')
    previous=json.loads((out/'result.json').read_text()) if (out/'result.json').exists() else {}
    start=time.perf_counter();results={}
    for seat in (0,1):
        defender=SOGPolicy(search,seat,blocks[seat]);other=StableActualD1(defender)
        players=[other,other];players[seat]=defender
        controls=HybridRolloutControls(hybrid,t,counts=(256,),seed=a.seed+seat,inference_rows=16384)
        saved=[r for r in read_rows(out/'matches.jsonl') if r['seat']==seat]
        assert [r['index'] for r in saved]==list(range(len(saved)))
        values=[r['controlled'] for r in saved]
        for i in range(len(saved),a.games):
            rng=np.random.default_rng(a.seed+seat*10000+i+50000000)
            controls.generator.manual_seed(a.seed+seat*10000+i+70000000)
            record=play(d,t,players,rng,control=controls,tracked=seat);values.append(record['controlled'])
            with (out/'matches.jsonl').open('a') as f:f.write(json.dumps(dict(seat=seat,index=i,**record))+'\n')
            event(stage='evaluation',candidate=a.name,seat=seat,completed=i+1,requested=a.games,
                  score=old.stats(values),seconds=time.perf_counter()-start)
        results[f'P{seat+1}']=old.stats(values)
        del defender,other,players,controls;cleanup()
    gap=100-sum(r['win_percent'] for r in results.values())
    half=math.hypot(*[(r['ci95'][1]-r['ci95'][0])/2 for r in results.values()])
    result=dict(config=config,scores=results,gap=gap,gap_ci=[gap-half,gap+half],
                scoring_seconds=previous.get('scoring_seconds',0)+time.perf_counter()-start,
                opening_metrics=blocks[0].metrics)
    old.atomic(out/'result.json',result);event(stage='score_complete',candidate=a.name,**result)


@torch.no_grad()
def gates(a,d,t,c):
    from scripts.pbs_gsg_search import GSGTree
    net,_=load_model(d,t,c,a)
    rows=torch.load(LAB/a.queries,map_location='cpu',weights_only=False)
    results=[]
    for actor in (0,1):
        bb=[r for r in rows if r['actor']==actor and 20<=r['last']<28][:4]
        assert len(bb)==4
        x=torch.stack([r['x'] for r in bb]).to(d);y=torch.stack([r['y'] for r in bb]).to(d)
        lower=min(r['last'] for r in bb)
        tree=GSGTree(t.shape[-1],lower,actor,d.device,2)
        values=[];policies=[]
        for cls,graph in ((MixedRootChoiceEngine,False),(RelativeMixedChoiceEngine,False),(RelativeMixedChoiceEngine,True)):
            e=cls(tree,d,t,len(bb),net=net,actual_lasts=[r['last'] for r in bb],graph=graph)
            e.compile(x,y);e.advance(128);p,r,v,br=e.inspect()
            values.append([z.clone() for z in v]);policies.append([z.clone() for z in p]);e.close()
            del e,p,r,v,br;cleanup()
        for v,w in zip(values[1],values[2]):torch.testing.assert_close(v,w,rtol=3e-4,atol=3e-9)
        for p,q in zip(policies[0],policies[1]):torch.testing.assert_close(p,q,rtol=3e-4,atol=3e-6)
        mass=(y@d.T,x@d);joint=(x*mass[0]).sum(1)
        errors=[]
        for s in (0,1):
            diff=(values[1][s][:,0]-values[0][s][:,0])/mass[s].clamp_min(1e-30)
            errors.append((diff.square()*(x,y)[s]*mass[s]).sum(1)/joint)
        supported=float(torch.stack(errors).mean().sqrt())
        assert supported<2e-5
        row=dict(actor=actor,supported_value_rmse=supported,graph_parity=True,rows=len(bb))
        results.append(row);event(stage='gate',**row)
        del values,policies;cleanup()
    # Reusing a stored CPU opening must preserve actual behavioral rows.
    x=d.new_full((1,len(d)),1/len(d))
    search=BudgetChoiceSearch(d,t,net,updates=64,extra_edges=0)
    q=search.solve(0,x,x,updates=64)
    for seat,h in ((0,0),(1,1)):
        p=SOGPolicy(search,seat,q);block=PolicyBlock(q,seat)
        other=SOGPolicy(search,seat,block)
        torch.testing.assert_close(p.tensor_probabilities([h],seat),other.tensor_probabilities([h],seat),rtol=0,atol=0)
    event(stage='gates_complete',results=results)


@torch.no_grad()
def targets(a,d,t,c):
    out=STUDY/a.name;out.mkdir(exist_ok=True)
    net,_=load_model(d,t,c,a)
    rows=torch.load(LAB/a.queries,map_location='cpu',weights_only=False)
    # Collect a spread of actual saved early/middle inference queries. Never use
    # D1 evaluation histories to produce supervision.
    selected=[]
    for actor in (0,1):
        for lo,hi in ((1,16),(16,32),(32,48),(48,59)):
            group=[r for r in rows if r['actor']==actor and lo<=r['last']<hi]
            selected.extend(diverse_rows(group,min(24,len(group)),seed=lo+actor))
    configs=[('current',4096,False),('relative',4096,True),('deeper_relative',16384,True)]
    sets={};timing={}
    for name,edges,relative in configs:
        path=out/f'{name}.pt'
        if path.exists():sets[name]=torch.load(path,map_location='cpu',weights_only=False);continue
        data=[];start=time.perf_counter()
        for rr,detail in mixed_teacher_batches(d,t,net,selected,updates=128,batch=a.batch,span=8,
                extra_edges=edges,relative_average=relative,gap_target=.01,max_updates=256):
            data.extend(rr);event(stage='target_probe',candidate=name,completed=len(data),requested=len(selected),details=detail)
        old.save(path,data);sets[name]=data;timing[name]=time.perf_counter()-start;cleanup()
    lookup={name:{r['key']:r for r in rows} for name,rows in sets.items()}
    comparisons={}
    for name in ('relative','deeper_relative'):
        errors=[];uniform=[]
        for key,r in lookup['current'].items():
            q=lookup[name][key];x,y=r['x'].to(d),r['y'].to(d)
            mass=(y@d.T,x@d);joint=(x*mass[0]).sum()
            diff=torch.cat([q[f'v{s}']-r[f'v{s}'] for s in (0,1)]).to(d)
            if float(joint)>0:
                weight=torch.cat((x*mass[0],y*mass[1]))/(2*joint)
                errors.append(float((diff.square()*weight).sum()))
            uniform.append(float(diff.square().mean()))
        comparisons[name]=dict(joint_supported=len(errors),posterior_rmse=float(np.mean(errors)**.5) if errors else None,
            uniform_rmse=float(np.mean(uniform)**.5))
    result=dict(n=len(selected),comparisons=comparisons,seconds=timing)
    old.atomic(out/'result.json',result);event(stage='targets_complete',**result)


@torch.no_grad()
def timing(a,d,t,c):
    """Size the larger teacher on a real, densely populated early input bin."""
    out=STUDY/a.name;out.mkdir(exist_ok=True)
    net,_=load_model(d,t,c,a)
    rows=torch.load(LAB/a.queries,map_location='cpu',weights_only=False)
    groups=collections.defaultdict(list)
    for row in rows:
        if 0<=row['last']<32:groups[row['last']//8,row['actor']].append(row)
    eligible=[key for key,rr in groups.items() if len(rr)>=max(128,a.batch)
              and (a.timing_actor<0 or key[1]==a.timing_actor)]
    assert eligible,'No saved early bin large enough for requested timing batch'
    key=min(eligible);selected=diverse_rows(groups[key],min(a.timing_rows,len(groups[key])),seed=a.seed)
    torch.cuda.reset_peak_memory_stats();start=time.perf_counter();details=[];completed=0
    for rr,detail in mixed_teacher_batches(d,t,net,selected,updates=128,batch=a.batch,span=8,
            extra_edges=a.teacher_edges,relative_average=True,gap_target=.01,max_updates=256):
        details.append(detail);completed+=len(rr)
        event(stage='teacher_timing',candidate=a.name,completed=completed,requested=len(selected),**detail)
    seconds=time.perf_counter()-start
    result=dict(n=len(selected),batch=a.batch,teacher_edges=a.teacher_edges,bin=list(key),
        seconds=seconds,labels_per_second=len(selected)/seconds,details=details,
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
    old.atomic(out/'timing.json',result);event(stage='teacher_timing_complete',candidate=a.name,**result)


def fit(a,d,t,c):
    out=STUDY/a.name;out.mkdir(exist_ok=True)
    net,state=load_model(d,t,c,a);assert 'replay' in state
    fresh=torch.load(LAB/a.labels,map_location='cpu',weights_only=False)
    replay=list({r['key']:r for r in state['replay']+fresh}.values())
    cache=FitData(model(d,t,c,'small'),replay);keys={r['key'] for r in fresh}
    fresh_train=cache.train[torch.tensor([replay[i]['key'] in keys for i in cache.train.cpu().tolist()],device=d.device)]
    opt=torch.optim.Adam(net.parameters(),lr=.003);opt.load_state_dict(state['optimizer'])
    torch.manual_seed(2026112201);net.requires_grad_(True);start=time.perf_counter()
    for step in range(4001):
        if step in (0,1000,4000):
            event(stage='fit_probe',candidate=a.name,step=step,train=metric(net,cache,cache.train),valid=metric(net,cache,cache.valid),seconds=time.perf_counter()-start)
        if step==4000:break
        ix=torch.cat((fresh_train[torch.randint(len(fresh_train),(64,),device=d.device)],cache.train[torch.randint(len(cache.train),(64,),device=d.device)]))
        raw=net.predict(cache.last[ix],cache.x[ix],cache.y[ix],cache.actor[ix],bounded=False)
        loss=(torch.nn.functional.smooth_l1_loss(raw,cache.target[ix],reduction='none')*cache.weights[ix]).sum(1).mean()+.001*net.correction.square().mean()
        assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    net.requires_grad_(False);net.prepare()
    state.update(model={'correction':net.correction.detach().cpu()},optimizer=opt.state_dict(),replay=replay,
                 probe=dict(labels=a.labels,steps=4000,source=a.source))
    old.save(out/'checkpoint.pt',state);event(stage='fit_probe_complete',candidate=a.name,seconds=time.perf_counter()-start)


def main(a):
    STUDY.mkdir(exist_ok=True)
    event(stage='starting',mode=a.mode,candidate=a.name,pid=os.getpid(),config=vars(a))
    d,t,c=setup()
    assert d.is_cuda,'The study must run on the rented GPU'
    {'gates':gates,'targets':targets,'timing':timing,'score':score,'fit':fit}[a.mode](a,d,t,c)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['gates','targets','timing','score','fit'],required=True)
    p.add_argument('--source',default='matrix_cycles_repeat/checkpoint.pt');p.add_argument('--name',default='probe')
    p.add_argument('--queries',default='matrix_cycles_repeat/queries_16.pt');p.add_argument('--labels',default='')
    p.add_argument('--early-edges',type=int,default=0);p.add_argument('--early-plies',type=int,default=3)
    p.add_argument('--mix-previous',type=int,default=0);p.add_argument('--games',type=int,default=32)
    p.add_argument('--batch',type=int,default=16);p.add_argument('--seed',type=int,default=2026112251)
    p.add_argument('--teacher-edges',type=int,default=16384)
    p.add_argument('--timing-rows',type=int,default=256)
    p.add_argument('--timing-actor',type=int,choices=[-1,0,1],default=-1)
    p.add_argument('--opening-from',default='',help='Reuse a checked identical policy opening on a different score panel')
    a=p.parse_args()
    try:main(a)
    except Exception:event(stage='failed',candidate=a.name,error=traceback.format_exc());raise
