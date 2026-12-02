"""Finite M-structure study: fit, validate, uniform-four build, policy score.

All artifacts are isolated. No old solver or queue code is modified.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import gc
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT/'artifacts/pbs_sog_learning_lab_20261121'
OUT=LAB/'m_structure_20261126'
SOURCE=LAB/'matrix_fit_review_20261122/projected_payoff.pt'


def read(p):return json.loads(p.read_text()) if p.exists() else {}
def atomic(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,allow_nan=False));tmp.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def event(**v):
    v=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**v)
    atomic(OUT/'status.json',v)
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
    print(json.dumps(v),flush=True)
def clean():
    import torch
    gc.collect();torch.cuda.empty_cache()
def setup(path=SOURCE):
    from scripts.benchmark_pbs_block_d1 import setup as game
    from scripts.pbs_m_structure import load_model
    d,t,c=game();return d,t,c,load_model(path,d,t,c)

def policy_identity(kind):
    names=('pbs_m_structure.py','pbs_range_m_engine.py','pbs_large_choice.py',
        'pbs_large_tree.py','pbs_large_search.py','pbs_sog_committed.py')
    timings=[v for v in read(OUT/'smoke.json')['timing'] if v['last']==-1 and v['arm']==('ranges' if kind=='ranges' else 'dense')]
    leaf_rows=min(timings,key=lambda v:v['seconds_per_update']).get('leaf_rows',16384)
    return dict(kind=kind,matrix_sha=sha(OUT/f'{kind}.pt'),depth=4,updates=4096,extra_edges=0,opening_leaf_rows=leaf_rows,
        later_updates=512,later_extra=4096,commit_to_frontier=True,gadget_alpha=1.,
        code={n:sha(ROOT/'scripts'/n) for n in names})


def fit(steps=2000):
    import torch
    from scripts.pbs_m_refit import MatrixData,validated_replay
    from scripts.pbs_m_structure import StructuredM
    from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
    d,t,c,original=setup()
    base=(original.call_utility+original.correction).clamp(-1,1).detach()
    fresh=torch.load(LAB/'matrix_refit_20261125/teacher_rows.pt',map_location='cpu',weights_only=False)
    frontier=torch.load(LAB/'matrix_refit_20261125/frontier_rows.pt',map_location='cpu',weights_only=False)
    old=torch.load(LAB/'matrix_cycles_richer_20261122/checkpoint.pt',map_location='cpu',weights_only=False)['replay']
    data=[];audits=[]
    for rows in (fresh,frontier,old):
        rows,audit=validated_replay(d,rows);audits.append(audit);data.append(MatrixData(d,rows))
    atomic(OUT/'dataset.json',dict(audits=audits,source_sha256=sha(SOURCE),
        split='SHA256(public history) modulo 5; all rows for a history stay together',
        sampling=[32,32,64],note='Teacher averages are approximate targets, not exact equilibrium labels.'))
    def metrics(net):
        return {name:ds.metrics(net,ds.valid) for name,ds in zip(('expanded','frontier','historical'),data)}
    atomic(OUT/'baseline_fit.json',metrics(original))
    summary={}
    for kind in ('dense','rank16','rank64','features','ranges'):
        path=OUT/f'{kind}.pt'
        prior=read(OUT/f'{kind}_fit.json')
        if path.exists() and prior:
            if prior.get('steps',2000)>=steps:
                summary[kind]=prior;continue
            archive=OUT/f'screen_{prior.get("steps",2000)}'
            archive.mkdir(exist_ok=True)
            for filename in (f'{kind}.pt',f'{kind}_fit.json',f'{kind}_curve.json'):
                if not (archive/filename).exists():shutil.copy2(OUT/filename,archive/filename)
        torch.manual_seed(261126)
        if kind=='dense':
            net=ChoiceMatrixValue(d,t);net.correction.data.copy_(original.correction)
        else:net=StructuredM(d,t,c,base,kind).to(d.device)
        net.requires_grad_(True)
        opt=torch.optim.Adam(net.parameters(),lr=.003)
        curves=[];best=None;start=time.perf_counter()
        for step in range(steps+1):
            if step in (0,250,1000,2000,4000,8000,12000) or step==steps:
                with torch.no_grad():scores=metrics(net)
                selection=.5*scores['expanded']['fit_rmse']+.5*scores['frontier']['fit_rmse']
                row=dict(step=step,seconds=time.perf_counter()-start,metrics=scores,selection=selection)
                if kind=='ranges':
                    with torch.no_grad():
                        ds=data[0];ix=ds.valid[:2048]
                        own=torch.where(ds.actor[ix,None]==0,ds.x[ix],ds.y[ix])
                        other=torch.where(ds.actor[ix,None]==0,ds.y[ix],ds.x[ix])
                        gates=net.gate(ds.last[ix],own,other)
                        row['gate']=dict(mean=float(gates.mean()),std=float(gates.std()),
                            minimum=float(gates.min()),maximum=float(gates.max()),
                            expert_rms_difference=float((net.matrices()[:,0]-net.matrices()[:,1]).square().mean().sqrt()))
                curves.append(row);event(stage='fitting',arm=kind,fit_updates=steps,**row)
                if step>0 and (best is None or selection<best['selection']):
                    best=row
                    if kind=='ranges':payload=dict(kind=kind,state={k:v.cpu() for k,v in net.state_dict().items()})
                    else:
                        compiled=net if kind=='dense' else net.compile_static(t)
                        payload=dict(kind=kind,arch='matrix_choice',model={'correction':compiled.correction.detach().cpu()})
                        if kind!='dense':
                            ix=data[0].valid[:32]
                            with torch.no_grad():torch.testing.assert_close(compiled.predict(data[0].last[ix],data[0].x[ix],data[0].y[ix],data[0].actor[ix]),
                                net.predict(data[0].last[ix],data[0].x[ix],data[0].y[ix],data[0].actor[ix]),atol=2e-6,rtol=2e-5)
                    payload.update(source_sha256=sha(SOURCE),selected_step=step,metrics=row)
                    torch.save(payload,path)
                atomic(OUT/f'{kind}_curve.json',curves)
            if step==steps:break
            batches=[]
            for ds,n in zip(data,(32,32,64)):
                ids=ds.train[torch.randint(len(ds.train),(n,),device=d.device)]
                batches.append([getattr(ds,k)[ids] for k in ('last','x','y','actor','target','weights')])
            last,x,y,actor,target,weights=[torch.cat(parts) for parts in zip(*batches)]
            pred=net.predict(last,x,y,actor,bounded=True)
            loss=(torch.nn.functional.smooth_l1_loss(pred,target,reduction='none')*weights).sum(1).mean()
            # Small correction regularizer shared across parameterizations.
            matrix=(net.call_utility+net.correction).clamp(-1,1) if kind=='dense' else net.matrices()
            call=net.call_utility[:,None] if kind=='ranges' else net.call_utility
            loss=loss+.001*(matrix-call).square().mean()
            if not bool(torch.isfinite(loss)):raise RuntimeError('Nonfinite fit loss')
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            with torch.no_grad():
                if kind=='dense':net.correction.copy_((net.call_utility+net.correction).clamp(-1,1)-net.call_utility)
                if kind=='ranges':net.experts.clamp_(-1,1)
        summary[kind]=dict(best=best,curves=curves,seconds=time.perf_counter()-start,steps=steps)
        atomic(OUT/f'{kind}_fit.json',summary[kind]);atomic(OUT/'fit_summary.json',summary)
        if kind=='ranges':
            from scripts.pbs_m_structure import load_model
            chosen=load_model(path,d,t,c)
            ds=data[0];allgate=[];alllast=[]
            with torch.no_grad():
                for ix in ds.train.split(1024):
                    own=torch.where(ds.actor[ix,None]==0,ds.x[ix],ds.y[ix])
                    other=torch.where(ds.actor[ix,None]==0,ds.y[ix],ds.x[ix])
                    allgate.append(chosen.gate(ds.last[ix],own,other));alllast.append(ds.last[ix])
                gg,ll=torch.cat(allgate),torch.cat(alllast)
                means=d.new_full((t.shape[-1],),.5);variation=[]
                for claim in ll.unique().tolist():
                    group=gg[ll==claim];means[claim]=group.mean();variation.append((group-group.mean()).square())
                matrices=chosen.matrices()
                compiled=ChoiceMatrixValue(d,t)
                compiled.correction.copy_(means[:,None,None]*matrices[:,0]+(1-means[:,None,None])*matrices[:,1]-compiled.call_utility)
                compiled.prepare()
                ablation=dict(range_metrics=metrics(chosen),fixed_mean_gate_metrics=metrics(compiled),
                    within_claim_gate_std=float(torch.cat(variation).mean().sqrt()),
                    gate_mean_by_claim=means.cpu().tolist())
                atomic(OUT/'range_gate_ablation.json',ablation)
                torch.save(dict(kind='range_mean',arch='matrix_choice',model={'correction':compiled.correction.cpu()}),OUT/'range_mean.pt')
            del chosen,compiled
        del net,opt;clean()
    event(stage='fit_complete',arms=list(summary))


def smoke():
    import torch
    import importlib.util
    spec=importlib.util.spec_from_file_location('m_checks',ROOT/'tests/check_pbs_m_structure_gpu.py')
    checks_module=importlib.util.module_from_spec(spec);spec.loader.exec_module(checks_module)
    from scripts.pbs_large_tree import LargeTree
    from scripts.pbs_large_choice import LargeChoiceEngine
    from scripts.pbs_range_m_engine import RangeChoiceEngine
    checks=checks_module.run();event(stage='correctness_passed',**checks)
    from scripts.audit_pbs_m_fit_support import run as audit
    support=audit();event(stage='fit_support_audited',results=support)
    timing=[]
    for kind in ('dense','ranges'):
        d,t,c,net=setup(OUT/f'{kind}.pt')
        with torch.no_grad():
            for last,depth,leaf_rows in ((35,4,16384),(-1,4,8192),(-1,4,16384),(-1,4,32768),(-1,4,65536)):
                torch.cuda.reset_peak_memory_stats()
                tree=LargeTree(t.shape[-1],last,0,d.device,depth,[])
                cls=RangeChoiceEngine if kind=='ranges' else LargeChoiceEngine
                e=cls(tree,d,t,net=net,graph=True);e.leaf_rows=leaf_rows
                x=d.new_full((1,len(d)),1/len(d));start=time.perf_counter();e.compile(x,x)
                torch.cuda.synchronize();compile_seconds=time.perf_counter()-start
                start=time.perf_counter();e.advance(32);torch.cuda.synchronize()
                row=dict(arm=kind,last=last,depth=depth,edges=tree.e,leaf_rows=leaf_rows,
                    compile_seconds=compile_seconds,seconds_per_update=(time.perf_counter()-start)/32,
                    memory_gib=torch.cuda.max_memory_allocated()/2**30)
                assert all(bool(torch.isfinite(p).all()) for p in e.p)
                timing.append(row);event(stage='timing',**row)
                e.close();del e,tree;clean()
        del net;clean()
    atomic(OUT/'smoke.json',dict(checks=checks,timing=timing))


def build(kind):
    import torch
    from scripts.pbs_large_tree import LargeTree
    from scripts.pbs_large_choice import LargeChoiceEngine
    from scripts.pbs_range_m_engine import RangeChoiceEngine
    from scripts.pbs_large_choice_export import export_large_engine
    from scripts.pbs_sog_committed import save_plan
    from scripts.run_pbs_large_overnight import opening_telemetry
    folder=OUT/kind/'opening'
    ident=policy_identity(kind)
    if (folder/'complete.json').exists():
        assert read(folder/'complete.json')['identity']==ident;return
    assert shutil.disk_usage(OUT).free>2.5*2**30,'Preserve existing artifacts: insufficient export space'
    d,t,c,net=setup(OUT/f'{kind}.pt')
    with torch.no_grad():
        tree=LargeTree(t.shape[-1],-1,0,d.device,4,[])
        e=(RangeChoiceEngine if kind=='ranges' else LargeChoiceEngine)(tree,d,t,net=net,graph=True)
        e.leaf_rows=ident['opening_leaf_rows']
        x=d.new_full((1,len(d)),1/len(d));e.compile(x,x)
        began=time.perf_counter()
        while int(e.counter)<4096:
            e.advance(min(128,4096-int(e.counter)));torch.cuda.synchronize()
            row=dict(arm=kind,update=int(e.counter),target=4096,edges=tree.e,
                seconds=time.perf_counter()-began,**opening_telemetry(e))
            event(stage='opening_cfr',**row)
            with (OUT/f'{kind}_opening.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        plan=export_large_engine(e,0,dict(updates=4096,edges=tree.e,arm=kind,seconds=time.perf_counter()-began))
        del e,tree;clean();receipt=save_plan(folder,plan,ident)
        event(stage='opening_saved',arm=kind,bytes=sum(z['compressed_bytes'] for z in receipt['arrays'].values()))


def score(kind,games):
    import numpy as np
    import torch
    from scripts.pbs_large_search import LargeChoiceSearch
    from scripts.pbs_range_m_engine import RangeChoiceSearch
    from scripts.pbs_sog_committed import CommittedPolicy
    from scripts import run_pbs_c4_hybrid as loader
    from scripts.pbs_sog_stable_d1 import StableActualD1
    from scripts.pbs_minraise_d1 import MinRaiseD1,path_details
    from scripts.pbs_sog_evaluation import play
    from scripts.run_pbs_minraise_d1 import records,summarize
    from scripts.pbs55_runtime import Opponent55
    from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
    d,t,c,net=setup(OUT/f'{kind}.pt');folder=OUT/kind
    loader.OUT=folder
    plan=loader.native_plan(folder/'opening',policy_identity(kind))
    context={}
    def progress(v):event(stage='later_search',arm=kind,**context,**v)
    cls=RangeChoiceSearch if kind=='ranges' else LargeChoiceSearch
    search=cls(d,t,net,updates=512,extra_edges=4096,passes=2,selection_updates=16,progress=progress)
    policies=[CommittedPolicy(search,s,plan.block(s),max_blocks=32) for s in (0,1)]
    attackers={n:[MinRaiseD1(p,n,base=StableActualD1(p)) for p in policies] for n in (0,2)}
    class Controls(HybridRolloutControls):
        prefix=0;attacker_seat=-1
        def baselines(self,histories,joint,actual,probabilities,columns,legal,last,actor,defender):
            if actor==self.attacker_seat and all(int(h).bit_count()//2<self.prefix for h in histories):
                assert bool(((probabilities>0).sum(-1)==1).all())
                return torch.zeros((*probabilities.shape,len(self.counts)),device=self.device,dtype=torch.float64)
            return super().baselines(histories,joint,actual,probabilities,columns,legal,last,actor,defender)
    control=Controls(Opponent55(ROOT/'artifacts/reference_hybrid152k/average_policy'),t,
        counts=(256,),seed=2026112400,inference_rows=16384)
    panels={n:[records(folder/f'n{n}',s) for s in (0,1)] for n in (0,2)}
    with torch.no_grad():
        for i in range(games):
            for n in (0,2):
                for s in (0,1):
                    if i<len(panels[n][s]):continue
                    seed=2026112400+s*1000003+i*1009
                    control.generator.manual_seed(seed+70000000);control.prefix=n;control.attacker_seat=1-s
                    players=[attackers[n][s],attackers[n][s]];players[s]=policies[s]
                    context.update(prefix=n,seat=s,completed=i)
                    event(stage='scoring',arm=kind,requested=games,**context)
                    start=time.perf_counter();before=policies[s].solves
                    row=play(d,t,players,np.random.default_rng(seed),control=control,tracked=s)
                    assert np.isfinite(row['controlled']) and -1e-6<=row['score']<=1+1e-6
                    row.update(seat=s,index=i,seed=seed,seconds=time.perf_counter()-start,
                        new_solves=policies[s].solves-before,**path_details(row['actions'],s,policies[s].opening,n))
                    atomic(folder/f'n{n}/records/p{s+1}_{i:07d}.json',row);panels[n][s].append(row)
                    result=summarize(panels[n],games);result.update(arm=kind,prefix=n)
                    atomic(folder/f'n{n}/result.json',result)
                    event(stage='evaluation',arm=kind,**context,scores=result['scores'],gap=result['gap'])


def main():
    p=argparse.ArgumentParser();p.add_argument('task',choices=['fit','smoke','build','score'])
    p.add_argument('--arm',default='ranges');p.add_argument('--games',type=int,default=16)
    p.add_argument('--fit-updates',type=int,default=2000);a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if a.task=='fit':fit(a.fit_updates)
    elif a.task=='smoke':smoke()
    elif a.task=='build':build(a.arm)
    else:score(a.arm,a.games)
    event(stage='task_complete',task=a.task,arm=a.arm)


if __name__=='__main__':
    try:main()
    except BaseException:event(stage='failed',error=traceback.format_exc());raise
