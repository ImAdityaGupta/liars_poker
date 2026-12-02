"""Frozen opening builds and actual-policy D1 scores for the two arms."""
import argparse
import time
import traceback
import shutil
import numpy as np
import torch
from scripts.pbs_continuation_study import ROOT,OUT,setup,read,atomic,save,sha,event,clean
from scripts.pbs_continuation_game_engine import ContinuationGameBank,ContinuationGameEngine,export_game_engine
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
from scripts.pbs_large_choice import LargeChoiceEngine
from scripts.pbs_large_search import LargeChoiceSearch
from scripts.pbs_large_tree import LargeTree
from scripts.pbs_sog_committed import CommittedPolicy,save_plan
from scripts.pbs_large_choice_export import export_large_engine


class GameSearch(LargeChoiceSearch):
    def solve(self,*args,**kwargs):
        # The search and evaluator are single-threaded. Restore even on failure.
        from scripts import pbs_large_search as module
        prior=module.LargeChoiceEngine;module.LargeChoiceEngine=ContinuationGameEngine
        try:return super().solve(*args,**kwargs)
        finally:module.LargeChoiceEngine=prior

def folder_for(kind,count,smoke=False):return OUT/('smoke' if smoke else f'policy{count}')/kind

def load(kind,count,smoke=False):
    d,t,c,original=setup();path=OUT/f'fit{count}/{kind}/model.pt'
    if smoke:
        path=folder_for(kind,count,True)/'model.pt'
        if not path.exists():
            base=(original.call_utility+original.correction).clamp(-1,1)
            m=base[:,None,None].expand(-1,2 if kind=='game' else 1,2 if kind=='game' else 1,-1,-1).clone()
            if kind=='game':
                torch.manual_seed(2611262317);m+=(.04*(1-base.abs())[:,None,None])*torch.randn_like(m).tanh();m.clamp_(-1,1)
            save(path,dict(experts=m.cpu(),kind=kind,smoke=True))
    item=torch.load(path,map_location=d.device,weights_only=False)
    if not smoke:
        from scripts.collect_pbs_continuation_games import CLAIMS
        assert item['claims']==CLAIMS, 'Refuse an incomplete fitted bank'
    if kind=='game':net=ContinuationGameBank(d,t,item['experts'])
    else:
        net=ChoiceMatrixValue(d,t)
        with torch.no_grad():net.correction.copy_(item['experts'][:,0,0]-net.call_utility)
        net.prepare()
    net.requires_grad_(False);return d,t,c,net,path

def identity(kind,count,model,smoke=False):
    timings=[r for r in read(OUT/'benchmark.json')['opening'] if r['arm']==kind]
    batch=min(timings,key=lambda r:r['seconds_per_update'])['leaf_rows']
    names=['pbs_continuation_game_engine.py','run_pbs_continuation_policy.py','pbs_large_choice.py','pbs_large_search.py','pbs_sog_committed.py']
    return dict(kind=kind,train_per_claim=count,matrix_sha=sha(model),depth=4,updates=32 if smoke else 8192,
        leaf_rows=batch,later_updates=512,later_extra_edges=4096,later_growth_passes=2,selection_updates=16,
        terminal_cutoff=10,gadget_alpha=1.,commit_to_frontier=True,code={n:sha(ROOT/'scripts'/n) for n in names})

@torch.no_grad()
def build(kind,count,smoke=False):
    d,t,c,net,path=load(kind,count,smoke);folder=folder_for(kind,count,smoke);ident=identity(kind,count,path,smoke)
    complete=folder/'opening/complete.json'
    if complete.exists():assert read(complete)['identity']==ident;return
    if shutil.disk_usage(OUT).free<2.0*2**30:raise RuntimeError('Fewer than 2 GiB free before compressed opening export')
    tree=LargeTree(t.shape[-1],-1,0,d.device,4,[])
    e=(ContinuationGameEngine if kind=='game' else LargeChoiceEngine)(tree,d,t,net=net,graph=True)
    e.leaf_rows=ident['leaf_rows'];x=d.new_full((1,len(d)),1/len(d));e.compile(x,x);began=time.perf_counter()
    from scripts.run_pbs_large_overnight import opening_telemetry
    while int(e.counter)<ident['updates']:
        e.advance(min(128,ident['updates']-int(e.counter)));torch.cuda.synchronize()
        event(stage='opening_cfr',arm=kind,train_per_claim=count,update=int(e.counter),updates=ident['updates'],
            edges=tree.e,seconds=time.perf_counter()-began,**opening_telemetry(e))
    metrics=dict(updates=int(e.counter),edges=tree.e,arm=kind,seconds=time.perf_counter()-began)
    plan=(export_game_engine if kind=='game' else export_large_engine)(e,0,metrics)
    del e,tree;clean();receipt=save_plan(folder/'opening',plan,ident)
    event(stage='opening_saved',arm=kind,train_per_claim=count,bytes=sum(z['compressed_bytes'] for z in receipt['arrays'].values()),seconds=time.perf_counter()-began)

@torch.no_grad()
def score(kind,count,games,smoke=False):
    from scripts import run_pbs_c4_hybrid as loader
    from scripts.pbs_sog_stable_d1 import StableActualD1
    from scripts.pbs_minraise_d1 import MinRaiseD1,path_details
    from scripts.pbs_sog_evaluation import play
    from scripts.run_pbs_minraise_d1 import records,summarize
    from scripts.pbs55_runtime import Opponent55
    from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
    from scripts.run_pbs_sog import stats
    d,t,c,net,path=load(kind,count,smoke);folder=folder_for(kind,count,smoke);ident=identity(kind,count,path,smoke)
    loader.OUT=folder;event(stage='loading_opening',arm=kind,train_per_claim=count)
    plan=loader.native_plan(folder/'opening',ident);context={}
    def progress(v):event(stage='later_search',arm=kind,train_per_claim=count,**context,**v)
    search=(GameSearch if kind=='game' else LargeChoiceSearch)(d,t,net,updates=512,extra_edges=4096,passes=2,selection_updates=16,progress=progress)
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
    manifest=dict(policy=ident,attacker='StableActualD1; N0/N2; no latent-action observation',control='H152 256 rollouts coefficient1',seed=2026112400)
    if (folder/'evaluation.json').exists():assert read(folder/'evaluation.json')==manifest
    else:atomic(folder/'evaluation.json',manifest)
    panels={n:[records(folder/f'n{n}',s) for s in (0,1)] for n in (0,2)}
    for i in range(games):
        for n in (0,2):
            for s in (0,1):
                if i<len(panels[n][s]):continue
                seed=2026112400+s*1000003+i*1009;control.generator.manual_seed(seed+70000000)
                control.prefix=n;control.attacker_seat=1-s;players=[attackers[n][s],attackers[n][s]];players[s]=policies[s]
                context.update(prefix=n,seat=s,completed=i);event(stage='scoring',arm=kind,train_per_claim=count,requested=games,**context)
                start=time.perf_counter();before=policies[s].solves
                row=play(d,t,players,np.random.default_rng(seed),control=control,tracked=s)
                assert np.isfinite(row['controlled']) and -1e-6<=row['score']<=1+1e-6
                row.update(seat=s,index=i,seed=seed,seconds=time.perf_counter()-start,new_solves=policies[s].solves-before,
                    **path_details(row['actions'],s,policies[s].opening,n))
                atomic(folder/f'n{n}/records/p{s+1}_{i:07d}.json',row);panels[n][s].append(row)
                result=summarize(panels[n],games);result.update(arm=kind,train_per_claim=count,prefix=n)
                other=folder_for('dense' if kind=='game' else 'game',count,smoke)
                paired={}
                for ss in (0,1):
                    rr=records(other/f'n{n}',ss);pairs=list(zip(panels[n][ss],rr))
                    if pairs:
                        assert all(a['seed']==b['seed'] for a,b in pairs)
                        sign=1 if kind=='game' else -1
                        paired[f'P{ss+1}']=stats([sign*(a['controlled']-b['controlled']) for a,b in pairs])
                result['paired_game_minus_dense']=paired
                atomic(folder/f'n{n}/result.json',result)
                event(stage='evaluation',arm=kind,train_per_claim=count,**context,scores=result['scores'],gap=result['gap'])
    atomic(folder/f'scored_{games}.json',dict(complete=True,games=games))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['build','score']);p.add_argument('--arm',choices=['dense','game'],default='game');p.add_argument('--train',type=int,default=128);p.add_argument('--games',type=int,default=64);p.add_argument('--smoke',action='store_true');a=p.parse_args()
    try:
        if a.task=='build':build(a.arm,a.train,a.smoke)
        else:score(a.arm,a.train,a.games,a.smoke)
    except BaseException:event(stage='failed',error=traceback.format_exc());raise
