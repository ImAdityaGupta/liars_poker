"""Two matched 256k/16-stage opening allocation variants, with root telemetry."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import gc
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import traceback
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
import numpy as np
import torch
from scripts import run_pbs_five_search as base
from scripts.control_pbs_leaf_study import atomic,utc
from scripts.pbs_deviation_allocation import frontier_distributions,choose_expansions,opening_rows,summarize_opening
from scripts.pbs_gsg_search import GSGTree
from scripts.pbs_sog import retain_growth_state
from scripts.pbs_sog_committed import MemoryChoiceEngine,export_engine,save_plan,load_plan

OUT=base.LAB/'deviation_allocation_20261124'
REPORT=ROOT/'docs/experiments/showdown_rank6/2026-11-24_16-15-00_deviation_allocation_comparison.md'
SPECS=[dict(name='deviation',label='50/25/25 reach',plan='deviation',cost_power=0.,depth=2,extra=262144,passes=16,later=4096),
       dict(name='deviation_cost',label='50/25/25 reach / sqrt(cost)',plan='deviation_cost',cost_power=.5,depth=2,extra=262144,passes=16,later=4096)]
CURRENT=''


def event(**row):
    row=dict(utc=utc(),candidate=CURRENT,**{k:v for k,v in row.items() if k!='candidate'})
    OUT.mkdir(parents=True,exist_ok=True)
    atomic(OUT/'status.json',row)
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)


def identity(spec,net,updates):
    value=base.plan_identity(spec,net,updates)
    value.update(exploration_floor=0.,allocation='edge quotas ordinary/P1-BR/P2-BR=50/25/25; tie-split exact BR',
        cost_power=spec['cost_power'],selection_leaf='explicit CALL/M; responding actor maximizes its leaf actions',
        allocation_code={name:hashlib.sha256((ROOT/'scripts'/name).read_bytes()).hexdigest()
                         for name in ('pbs_deviation_allocation.py','run_pbs_deviation_allocation.py')})
    return value


def telemetry(engine,folder,phase,stage,categories):
    average,current,weights=opening_rows(engine)
    update=int(engine.counter)
    row=dict(phase=phase,growth_stage=stage,update=update,edges=engine.tree.e,utc=utc(),
        average=summarize_opening(average,weights,categories),
        current=summarize_opening(current,weights,categories))
    path=folder/'opening_progress.json'
    data=json.loads(path.read_text()) if path.exists() else dict(observations=[])
    key=(phase,stage,update)
    data['observations']=[x for x in data['observations'] if (x['phase'],x['growth_stage'],x['update'])!=key]+[row]
    atomic(path,data)
    trace=folder/'root_rows';trace.mkdir(exist_ok=True)
    np.savez_compressed(trace/f'{phase}_{stage:02d}_{update:04d}.npz',
        average=average.astype('float32'),current=current.astype('float32'),weights=weights)
    return row


@torch.no_grad()
def build(spec,d,t,net,categories,updates=4096,smoke=False):
    folder=OUT/('smoke_'+spec['name'] if smoke else spec['name']);folder.mkdir(parents=True,exist_ok=True)
    bank=folder/'opening';ident=identity(spec,net,updates)
    if (bank/'complete.json').exists():
        event(stage='opening_reused',opening=str(bank))
        return load_plan(bank,ident)
    if shutil.disk_usage(OUT).free<8*2**30:raise RuntimeError('Need 8 GiB free; no old artifacts removed')
    cp=folder/'construction_checkpoint.pt.zst'
    state=None if smoke else base.checkpoint_load(cp,ident)
    extensions=state['extensions'] if state else []
    stages=state['stages'] if state else []
    used=state['used'] if state else 0
    start=state['stage'] if state else 0
    x=d.new_full((1,len(d)),1/len(d));previous=None;begin=time.perf_counter()
    for stage in range(start,spec['passes']+1):
        event(stage='building_tree',growth_stage=stage,growth_stages=spec['passes'],added_edges=used,smoke=smoke)
        tr=GSGTree(t.shape[-1],-1,0,d.device,2,extensions)
        e=MemoryChoiceEngine(tr,d,t,net=net,graph=d.is_cuda)
        e.compile(x,x)
        if state is not None:
            base.restore_checkpoint(e,state);del state;state=None
        elif previous is not None:
            base.transfer_fast(previous,e);del previous;previous=None;gc.collect()
        if stage<spec['passes']:
            tic=time.perf_counter();e.advance(16);e.close();base.clean()
            solve_seconds=time.perf_counter()-tic;tic=time.perf_counter()
            scores=frontier_distributions(e)
            new,cost,detail=choose_expansions(tr,scores,spec['extra']*(stage+1)//spec['passes']-used,
                                             cost_power=spec['cost_power'])
            extensions.extend(new);used+=cost
            row=dict(growth_stage=stage,edges=tr.e,added_total=used,solve_seconds=solve_seconds,
                selection_seconds=time.perf_counter()-tic,**detail)
            atomic(folder/'growth'/f'{stage:02d}.json',row)
            telemetry(e,folder,'growth',stage,categories)
            stages.append({k:v for k,v in row.items() if k!='selection'})
            event(stage='growth_complete',**stages[-1])
            previous=retain_growth_state(e);del e,tr,scores;base.clean();continue
        count=int(e.counter)
        if count==0:telemetry(e,folder,'final',stage,categories)
        while count<updates:
            n=min(128,updates-count);tic=time.perf_counter();e.advance(n)
            if d.is_cuda:torch.cuda.synchronize()
            count+=n
            trace=telemetry(e,folder,'final',stage,categories)
            event(stage='opening_solve',update=count,updates=updates,edges=tr.e,
                  high_card_percent=trace['average']['categories'].get('RankHigh'),
                  updates_per_second=n/(time.perf_counter()-tic),seconds=time.perf_counter()-begin,smoke=smoke)
            if not smoke and count%1024==0 and count<updates:
                base.checkpoint_save(cp,e,extensions,stage,used,stages,ident)
        metrics=dict(seconds=time.perf_counter()-begin,edges=tr.e,nodes=tr.n,updates=count,
            added_edges=used,stages=stages,boundary_depths=sorted({tr.masks[i].bit_count() for i in tr.boundary.cpu().tolist()}),
            selection_seconds=sum(s['selection_seconds'] for s in stages),cost_power=spec['cost_power'])
        event(stage='exporting_opening',**{k:v for k,v in metrics.items() if k!='stages'})
        plan=export_engine(e,0,metrics);del e,tr;base.clean()
        save_plan(bank,plan,ident)
        event(stage='opening_saved',seconds=metrics['seconds'],edges=metrics['edges'])
        # Keep the small rolling checkpoint until storage policy is revisited.
        return plan


def main(a):
    global CURRENT
    torch.set_num_threads(4)
    OUT.mkdir(parents=True,exist_ok=True)
    import fcntl
    lock=(OUT/'worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    base.OUT=OUT;base.REPORT=REPORT;base.event=event
    d,t,c,net=base.setup()
    from scripts.pbs55_runtime import SPEC,Opponent55
    from liars_poker.env import rules_for_spec
    categories=[kind for kind,_ in rules_for_spec(SPEC).claims]
    specs=[s for s in SPECS if not a.candidate or s['name']==a.candidate]
    if a.mode=='smoke':
        for spec in specs:
            CURRENT=spec['name'];plan=build(spec,d,t,net,categories,updates=8,smoke=True)
            restored=load_plan(OUT/('smoke_'+spec['name'])/'opening',identity(spec,net,8))
            for x,y in zip(plan.p,restored.p):torch.testing.assert_close(x,y,rtol=0,atol=0)
            atomic(OUT/f"smoke_{spec['name']}.json",dict(passed=True,utc=utc(),metrics=plan.metrics))
            del plan,restored;base.clean()
        event(stage='smokes_complete');return
    assert json.loads((OUT/'validation.json').read_text())['passed']
    assert all(json.loads((OUT/f"smoke_{s['name']}.json").read_text())['passed'] for s in specs)
    hybrid=Opponent55('artifacts/reference_hybrid152k/average_policy')
    plans={};runtimes={}
    for target in range(64,a.games+1,64):
        for spec in specs:
            CURRENT=spec['name'];folder=OUT/spec['name'];folder.mkdir(exist_ok=True)
            manifest=dict(spec=spec,opening=identity(spec,net,4096),later_updates=512,
                execution='commit_to_frontier_then_previous_own_action_gadget',attacker='StableActualD1',
                score_seed=2026112400,control='hybrid256_coefficient1')
            p=folder/'manifest.json'
            if p.exists():assert json.loads(p.read_text())==manifest,'Frozen study settings changed'
            else:atomic(p,manifest)
            if spec['name'] not in plans:plans[spec['name']]=build(spec,d,t,net,categories)
            runtimes[spec['name']]=base.evaluate(spec,plans[spec['name']],d,t,net,hybrid,target,runtimes.get(spec['name']))
    event(stage='complete',target_per_seat=a.games)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['smoke','run'],default='run')
    p.add_argument('--candidate',choices=[s['name'] for s in SPECS]);p.add_argument('--games',type=int,default=192)
    a=p.parse_args();assert a.games>0 and a.games%64==0
    try:main(a)
    except Exception:event(stage='failed',error=traceback.format_exc());raise
