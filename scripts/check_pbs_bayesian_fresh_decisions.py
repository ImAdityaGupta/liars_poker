"""Reuse one batched stronger teacher for a fresh actual-range decision panel."""
import argparse
import os
import subprocess
import sys
import time
import traceback
import numpy as np
import torch
from scripts.run_pbs_context_research import ROOT,OUT,setup,atomic,event,clean,read
from scripts.pbs_bayesian_leaf import BayesianLeaf
from scripts.pbs_bayesian_engine import BayesianEngine
from scripts.pbs_large_choice import LargeChoiceEngine
from scripts.pbs_large_tree import LargeTree
from scripts.pbs_large_search import LargeChoiceSearch
from scripts.pbs_sog_matrix_value import ChoiceMatrixValue
from scripts.pbs_m_refit import MatrixData
from scripts.control_pbs_leaf_study import identity,same


@torch.no_grad()
def run():
    d,t,c,original=setup();base=(original.call_utility+original.correction).clamp(-1,1)
    rows=torch.load(OUT/'broader_data/rows.pt',map_location='cpu',weights_only=False);ds=MatrixData(d,rows)
    pool=[rows[i] for i in ds.valid.cpu().tolist() if rows[i]['variant']==0]
    rng=np.random.default_rng(26112666);selected=[]
    for ply,n in [(4,12),(6,6),(5,3),(7,3)]:
        candidates=[r for r in pool if r['ply']==ply]
        selected.extend(candidates[int(i)] for i in rng.choice(len(candidates),min(n,len(candidates)),replace=False))
    groups={}
    for row in selected:groups.setdefault((row['actor'],row['last']),[]).append(row)
    folder=OUT/'fresh_decisions';folder.mkdir(exist_ok=True)
    atomic(folder/'recipe.json',dict(roots=len(selected),histories=[str(r['history']) for r in selected],
        teacher='Original M, two plies +16k edges, 1024 final updates, two growth stages',
        candidates='Same two-ply tree,512 CFR updates; only continuation structure/fit differs',
        caveat='First-action deviation values under frozen teacher continuation; not whole-game exploitability.'))
    references=[]
    for (actor,last),items in sorted(groups.items()):
        cache=folder/f'teacher_a{actor}_c{last}.pt'
        if cache.exists():references.extend(torch.load(cache,map_location='cpu',weights_only=False));continue
        x=torch.stack([r['x'] for r in items]).to(d);y=torch.stack([r['y'] for r in items]).to(d)
        def progress(v):event(stage='fresh_decision_teacher',completed=len(references),requested=len(selected),**v)
        q=LargeChoiceSearch(d,t,original,updates=1024,extra_edges=16384,passes=2,selection_updates=16,progress=progress).solve(items[0]['history'],x,y)
        leaf=q.e.leaves(q.reach,actor) if len(q.e.tree.boundary) else None
        _,actionq=q.e.backup(q.p,q.reach,actor,leaf)
        edges=torch.arange(int(q.e.tree.offsets[0]),int(q.e.tree.offsets[0]+q.e.tree.degrees[0]),device=d.device)
        mass=(y@d.T,x@d)[actor];rq=actionq[:,q.e.tree.local[edges]].transpose(1,2)/mass[:,:,None].clamp_min(1e-30)
        rp=q.p[actor][:,q.e.tree.local[edges]].transpose(1,2)
        saved=[dict(r,root_q=rq[i].cpu().clone(),root_policy=rp[i].cpu().clone(),root_columns=q.e.tree.column[edges].cpu().clone()) for i,r in enumerate(items)]
        torch.save(saved,cache);references.extend(saved)
        del q,leaf,actionq,rq,rp,x,y;clean()
    groups={}
    for row in references:groups.setdefault((row['actor'],row['last']),[]).append(row)
    summary={};all_rows=[]
    for name in ('original','dense_aux0','game_aux0','game_aux1'):
        if name=='original':model=original;cls=LargeChoiceEngine
        else:
            item=torch.load(OUT/'matched_bayesian'/f'{name}_seed261126.pt',map_location=d.device,weights_only=False)
            model=BayesianLeaf(d,t,base) if item['kind']=='game' else ChoiceMatrixValue(d,t)
            model.load_state_dict(item['state']);model.eval().requires_grad_(False);model.prepare()
            cls=BayesianEngine if item['kind']=='game' else LargeChoiceEngine
        scores=[];start=time.perf_counter()
        for (s,last),items in sorted(groups.items()):
            tree=LargeTree(t.shape[-1],last,s,d.device,2,[])
            x=torch.stack([r['x'] for r in items]).to(d);y=torch.stack([r['y'] for r in items]).to(d)
            e=cls(tree,d,t,len(items),net=model,graph=True);e.compile(x,y);e.advance(512)
            p,reach,v,br=e.inspect();joint=(x*(y@d.T)).sum(1)
            zero=sum((v[k][:,0]*(x,y)[k]).sum(1) for k in (0,1))/joint
            assert float(zero.abs().max())<3e-5
            edges=torch.arange(int(tree.offsets[0]),int(tree.offsets[0]+tree.degrees[0]),device=d.device)
            root=p[s][:,tree.local[edges]].transpose(1,2);own,other=(x,y) if s==0 else (y,x)
            w=own*(other@d.T);w/=w.sum(1,keepdim=True)
            for i,row in enumerate(items):
                assert torch.equal(tree.column[edges].cpu(),row['root_columns'])
                rq=row['root_q'].to(d);rp=row['root_policy'].to(d)
                record=dict(arm=name,history=str(row['history']),last=last,actor=s,ply=row['ply'],
                    root_regret=float(((rq.max(1).values-(root[i]*rq).sum(1))*w[i]).sum()),
                    teacher_root_regret=float(((rq.max(1).values-(rp*rq).sum(1))*w[i]).sum()))
                scores.append(record);all_rows.append(record)
            event(stage='fresh_decision_candidate',arm=name,completed=len(scores),requested=len(references))
            e.close();del e,tree,p,reach,v,br,x,y;clean()
        summary[name]=dict(roots=len(scores),mean_root_regret=float(np.mean([r['root_regret'] for r in scores])),seconds=time.perf_counter()-start)
        atomic(OUT/'bayesian_fresh_decisions.json',dict(summary=summary,rows=all_rows))
        if name!='original':del model;clean()
    atomic(OUT/'queue.json',dict(stage='complete',note='All finite architecture/data/decision diagnostics completed; no large policy build or old queue resumed.'))
    event(stage='fresh_decision_study_complete',summary=summary)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        old=read(OUT/'fresh_decisions_launch.json');assert not(old and same(old))
        with (OUT/'fresh_decisions.log').open('a') as f:
            q=subprocess.Popen([sys.executable,'-u','-m','scripts.check_pbs_bayesian_fresh_decisions'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True,env=dict(os.environ,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'))
        atomic(OUT/'fresh_decisions_launch.json',identity(q.pid));print(q.pid)
    else:
        try:
            while same(read(OUT/'bayesian_engine_launch.json')):time.sleep(5)
            assert read(OUT/'queue.json').get('stage')=='complete'
            from scripts.audit_pbs_bayesian_holdout import run as audit
            audit()
            atomic(OUT/'queue.json',dict(stage='fresh_decisions',note='Fresh held-out encountered-range decision panel; saved stronger teacher reused across all models.'))
            run()
        except BaseException:event(stage='failed',error=traceback.format_exc());atomic(OUT/'queue.json',dict(stage='failed',error=traceback.format_exc()));raise
