"""Research solver parity and held-out first-action tests, not full policies."""
import argparse
import os
import subprocess
import sys
import time
import traceback
import torch
from scripts.run_pbs_context_research import ROOT,OUT,setup,atomic,event,clean,read
from scripts.pbs_bayesian_leaf import BayesianLeaf
from scripts.pbs_bayesian_engine import BayesianEngine
from scripts.pbs_large_choice import LargeChoiceEngine
from scripts.pbs_large_tree import LargeTree
from scripts.control_pbs_leaf_study import identity,same


@torch.no_grad()
def run():
    d,t,c,original=setup();base=(original.call_utility+original.correction).clamp(-1,1)
    result=[];torch.manual_seed(261126);h=len(d)
    net=BayesianLeaf(d,t,base,noise=0).requires_grad_(False)
    # Equal modes exactly reproduce the original fixed game in both seats.
    for actor in (0,1):
        tree=LargeTree(t.shape[-1],len(t[0,0])-7,actor,d.device,2,[])
        x=torch.rand(2,h,device=d.device);y=torch.rand_like(x);x/=x.sum(1,keepdim=True);y/=y.sum(1,keepdim=True)
        profiles=[]
        for cls,model,graph in [(LargeChoiceEngine,original,True),(BayesianEngine,net,False),(BayesianEngine,net,True)]:
            e=cls(tree,d,t,2,net=model,graph=graph);e.compile(x,y);e.advance(128)
            p,r,v,br=e.inspect();profiles.append(([z.clone() for z in p],[z[:,0].clone() for z in v],[z[:,0].clone() for z in br]));e.close()
        errors=[]
        for entry in profiles[1:]:
            for a,b in zip(profiles[0][1],entry[1]):torch.testing.assert_close(a,b,atol=3e-6,rtol=3e-5);errors.append(float((a-b).abs().max()))
        for a,b in zip(profiles[1][0],profiles[2][0]):torch.testing.assert_close(a,b,atol=3e-5,rtol=3e-4)
        result.append(dict(actor=actor,max_value_error=max(errors)));del e,profiles;clean()
    atomic(OUT/'bayesian_engine_checks.json',dict(passed=True,checks=result));event(stage='bayesian_engine_checks_passed',checks=result)
    # A narrow continuation operator diagnostic against identical saved deeper Q.
    rows=torch.load(OUT/'decision_references.pt',map_location='cpu',weights_only=False)
    from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
    arms=[('original',None)]+[(name,OUT/'matched_bayesian'/f'{name}_seed261126.pt') for name in ('dense_aux0','game_aux0','game_aux1')]
    summary={};all_rows=[]
    for name,path in arms:
        if path is None:model=original;cls=LargeChoiceEngine
        else:
            item=torch.load(path,map_location=d.device,weights_only=False)
            model=BayesianLeaf(d,t,base) if item['kind']=='game' else ChoiceMatrixValue(d,t)
            model.load_state_dict(item['state']);model.eval().requires_grad_(False);model.prepare()
            cls=BayesianEngine if item['kind']=='game' else LargeChoiceEngine
        began=time.perf_counter();scores=[]
        for i,row in enumerate(rows):
            tree=LargeTree(t.shape[-1],row['last'],row['actor'],d.device,2,[])
            x=row['x'][None].to(d);y=row['y'][None].to(d);s=row['actor']
            e=cls(tree,d,t,net=model,graph=True);e.compile(x,y);e.advance(512)
            p,reach,v,br=e.inspect()
            joint=(x*(y@d.T)).sum();zero=((v[0][:,0]*x).sum()+(v[1][:,0]*y).sum())/joint
            assert float(zero.abs())<3e-5
            edges=torch.arange(int(tree.offsets[0]),int(tree.offsets[0]+tree.degrees[0]),device=d.device)
            assert torch.equal(tree.column[edges].cpu(),row['root_columns'])
            root=p[s][0,tree.local[edges]].T;rq=row['root_q'].to(d);rp=row['root_policy'].to(d)
            own,other=(x,y) if s==0 else (y,x);weights=(own*(other@d.T))[0];weights/=weights.sum()
            q=dict(arm=name,history=str(row['history']),last=row['last'],actor=s,
                root_regret=float(((rq.max(1).values-(root*rq).sum(1))*weights).sum()),
                teacher_root_regret=float(((rq.max(1).values-(rp*rq).sum(1))*weights).sum()),
                restricted_gap=float(sum((br[k][:,0]*(x,y)[k]).sum() for k in (0,1))/joint))
            scores.append(q);all_rows.append(q);event(stage='bayesian_local_decision',completed=i+1,requested=len(rows),**q)
            e.close();del e,tree,p,reach,v,br;clean()
        summary[name]=dict(rows=len(scores),mean_root_regret=sum(r['root_regret'] for r in scores)/len(scores),seconds=time.perf_counter()-began)
        atomic(OUT/'bayesian_decisions.json',dict(summary=summary,rows=all_rows,interpretation='Shallow first-action diagnostic versus fixed teacher Q; not whole-game strength.'))
        if path is not None:del model;clean()
    from scripts.audit_pbs_bayesian_holdout import run as audit_holdout
    audit_holdout()
    atomic(OUT/'queue.json',dict(stage='complete',note='Matched fitting, two-sided leaf decisions and clustered holdout audit complete; review before any large policy build.'))
    event(stage='bayesian_decisions_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        old=read(OUT/'bayesian_engine_launch.json');assert not(old and same(old))
        with (OUT/'bayesian_engine.log').open('a') as f:
            q=subprocess.Popen([sys.executable,'-u','-m','scripts.check_pbs_bayesian_engine'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True,env=dict(os.environ,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'))
        atomic(OUT/'bayesian_engine_launch.json',identity(q.pid));print(q.pid)
    else:
        try:
            while same(read(OUT/'matched_bayesian_launch.json')):time.sleep(5)
            assert read(OUT/'queue.json').get('stage')=='complete'
            atomic(OUT/'queue.json',dict(stage='bayesian_engine',note='Joint outer-CFR leaf update: correctness and held-out local decisions, no nested leaf solve.'))
            run()
        except BaseException:event(stage='failed',error=traceback.format_exc());atomic(OUT/'queue.json',dict(stage='failed',error=traceback.format_exc()));raise
