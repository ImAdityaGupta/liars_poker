"""Frozen final-candidate recipe and auditable, bounded architecture selection."""
import math
import statistics as st
from scripts.pbs_continuation_study import ROOT,OUT,read,atomic,sha,event

FINAL=OUT/'final'

def recipe():
    return dict(version=1,opening=dict(depth=4,extra_edges=2097152,stages=16,selection_updates=16,
        allocation='50/25/25 reach/P1-BR/P2-BR',updates=8192,max_depth=8),
        later=dict(depth=2,extra_edges=65536,stages=4,selection_updates=16,updates=1024,max_depth=8,terminal_cutoff=10),
        gadget_alpha=.5,commit_to_frontier=True,train_per_claim=512,
        averaging='float32 linear own reach; retain compatible real-action regrets, restart average after growth',
        evaluation=dict(prefixes=[0,1,2],targets=[16,64,128,256],opponents=['G50','H152'],controls=256,
            seed=2026112700,exact_opening=True))

def paired_stats(values):
    mean=st.mean(values);half=1.96*st.stdev(values)/math.sqrt(len(values)) if len(values)>1 else float('inf')
    return dict(n=len(values),mean_pp=100*mean,ci95_pp=[100*(mean-half),100*(mean+half)])

def comparison(count=512):
    import torch
    panels={};deltas=[]
    for prefix in (0,2):
        seats=[]
        for seat in (0,1):
            values=[]
            dd=sorted((OUT/f'policy{count}/dense/n{prefix}/records').glob(f'p{seat+1}_*.json'))
            gg=sorted((OUT/f'policy{count}/game/n{prefix}/records').glob(f'p{seat+1}_*.json'))
            for dp,gp in zip(dd,gg):
                a,b=read(dp),read(gp);assert a['seed']==b['seed'] and a['index']==b['index']
                values.append(b['controlled']-a['controlled'])
            assert len(values)>=64,'Complete both 64-per-seat panels before selection'
            seats.append(values);deltas.append(values)
        n=min(map(len,seats));panels[f'N{prefix}']=paired_stats([(seats[0][i]+seats[1][i])/2 for i in range(n)])
    n=min(map(len,deltas));pooled=paired_stats([sum(v[i] for v in deltas)/4 for i in range(n)])
    validation={}
    for arm in ('dense','game'):
        metrics=[]
        for claim in range(3,68):
            item=torch.load(OUT/f'fit{count}/{arm}/claim_{claim:02d}.pt',map_location='cpu',weights_only=False)
            metrics.append(item['validation_256']['weighted_rmse'])
        validation[arm]=st.mean(metrics)
    return dict(count=count,paired_game_minus_dense=pooled,panels=panels,validation_rmse=validation,
        note='Selection uses matched standard-control scores for paired differences; exact-opening scores are separately reported.')

def decide(c):
    p=c['paired_game_minus_dense'];lo,hi=p['ci95_pp']
    harmful=any(v['ci95_pp'][1]<-1. for v in c['panels'].values())
    if harmful:return 'dense','Evidence of >1pp balanced regression against at least one attacker family',False
    if hi<0:return 'dense','Paired policy scores favor the single matrix',False
    if lo>0:return 'game','Paired policy scores favor the continuation game',False
    if c['validation_rmse']['game']<c['validation_rmse']['dense'] and p['mean_pp']>=-.5:
        return 'game','Inconclusive playing-strength comparison; better validation fit and no substantial point-estimate regression',True
    return 'dense','Inconclusive comparison; retain the simpler architecture without a supported advantage',True

def select(screen=False):
    c=comparison();lo,hi=c['paired_game_minus_dense']['ci95_pp']
    if screen:
        c['needs_topup']=lo<=0<=hi or any(v['ci95_pp'][0]<=0<=v['ci95_pp'][1] for v in c['panels'].values())
        atomic(FINAL/'selection_screen.json',c);event(stage='architecture_screen',**c);return c
    arm,reason,provisional=decide(c);model=OUT/f'fit512/{arm}/model.pt'
    result=dict(arm=arm,reason=reason,provisional=provisional,matrix_sha=sha(model),comparison=c,recipe=recipe())
    prior=read(FINAL/'selection.json')
    if prior:assert prior==result,'Frozen selection cannot change after construction'
    else:atomic(FINAL/'selection.json',result)
    event(stage='architecture_selected',arm=arm,reason=reason,provisional=provisional);return result

def identity():
    selection=read(FINAL/'selection.json');assert selection
    source=OUT/f"fit512/{selection['arm']}/model.pt";assert sha(source)==selection['matrix_sha']
    files=['pbs_final_engine.py','pbs_final_build.py','pbs_final_study.py','pbs_final_evaluate.py',
        'pbs_continuation_game_engine.py','pbs_large_choice.py','pbs_large_tree.py','pbs_large_search.py',
        'pbs_regularized_gadget.py','pbs_sog_committed.py']
    return dict(recipe=recipe(),arm=selection['arm'],matrix_sha=sha(source),code={n:sha(ROOT/'scripts'/n) for n in files})

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--screen',action='store_true');a=p.parse_args();select(a.screen)
