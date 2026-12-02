"""Stronger local diagnostic: candidate prefix plus common teacher suffix.

Compute exact best responses in the larger restricted teacher tree, whose
distant leaves remain original CALL/M. This tests prefix mixing ratios that
first-action scores against a single equilibrium profile can miss. It is not
whole-game exploitability or the candidate's actual repeated-resolving policy.
"""
import argparse
import os
import subprocess
import sys
import time
import traceback
import numpy as np
import torch
from scripts.run_pbs_context_research import ROOT,OUT,setup,atomic,event,clean,read
from scripts.pbs_context_m import load_context,ContextM
from scripts.pbs_context_engine import ContextEngine
from scripts.pbs_large_choice import LargeChoiceEngine
from scripts.pbs_large_search import LargeChoiceSearch
from scripts.pbs_large_tree import LargeTree
from scripts.control_pbs_leaf_study import identity,same


@torch.no_grad()
def score_prefix(teacher,small,policy,x,y):
    e=teacher.e;full=e.tree;mapping={m:i for i,m in enumerate(full.masks)}
    mixed=[p.clone() for p in teacher.p]
    for node,mask in enumerate(small.masks):
        degree=int(small.degrees[node])
        if not degree:continue
        large=mapping[mask];s=int(small.actors[node])
        a=torch.arange(int(small.offsets[node]),int(small.offsets[node])+degree,device=x.device)
        b=torch.arange(int(full.offsets[large]),int(full.offsets[large])+degree,device=x.device)
        assert int(full.degrees[large])==degree
        assert torch.equal(small.column[a],full.column[b])
        mixed[s][:,full.local[b]]=policy[s][:,small.local[a]]
    reach=e.reaches(mixed,x,y);br=[];values=[]
    for seat in (0,1):
        leaf=e.leaves(reach,seat) if len(full.boundary) else None
        values.append(e.backup(mixed,reach,seat,leaf)[0][:,0])
        brleaf=e.leaves(reach,seat,best_response=True) if len(full.boundary) and seat==full.actor else leaf
        br.append(e.backup(mixed,reach,seat,brleaf,best_response=True)[0][:,0])
    joint=(x*(y@e.d.T)).sum(1)
    gap=sum((br[s]*(x,y)[s]).sum(1) for s in (0,1))/joint
    zero=sum((values[s]*(x,y)[s]).sum(1) for s in (0,1))/joint
    assert float(zero.abs().max())<3e-5
    defended0=-(br[1]*y).sum(1)/joint;defended1=-(br[0]*x).sum(1)/joint
    return gap,defended0,defended1


@torch.no_grad()
def run():
    d,t,c,original=setup();fits=read(OUT/'dense_supervision_fit.json')
    conditional=min(('row2_matrix','global4_matrix'),key=lambda k:fits[k]['best']['metrics']['weighted_rmse'])
    refs=[]
    for p in sorted((OUT/'fresh_decisions').glob('teacher_*.pt')):refs+=torch.load(p,map_location='cpu',weights_only=False)
    selected=sorted(refs,key=lambda r:(r['last'],r['actor'],r['history']))[::2]
    groups={}
    for r in selected:groups.setdefault((r['actor'],r['last']),[]).append(r)
    models={'original':original}
    for name in ('dense_vector','dense_matrix',conditional):models[name]=load_context(OUT/'dense_supervision'/f'{name}.pt',d,t,c)
    rows=[];start=time.perf_counter()
    for (actor,last),items in sorted(groups.items()):
        x=torch.stack([r['x'] for r in items]).to(d);y=torch.stack([r['y'] for r in items]).to(d)
        teacher=LargeChoiceSearch(d,t,original,updates=1024,extra_edges=16384,passes=2,selection_updates=16).solve(items[0]['history'],x,y)
        joint=(x*(y@d.T)).sum(1)
        reference_gap=sum((teacher.br[s][:,0]*(x,y)[s]).sum(1) for s in (0,1))/joint
        tree=LargeTree(t.shape[-1],last,actor,d.device,2,[])
        for name,model in models.items():
            cls=ContextEngine if isinstance(model,ContextM) else LargeChoiceEngine
            e=cls(tree,d,t,len(items),net=model,graph=True);e.compile(x,y);e.advance(512)
            policy=e.average()
            gap,v0,v1=score_prefix(teacher,tree,policy,x,y)
            for i,row in enumerate(items):
                rows.append(dict(arm=name,history=str(row['history']),last=last,actor=actor,
                    teacher_gap=float(reference_gap[i]),prefix_gap=float(gap[i]),defender_p1_value=float(v0[i]),defender_p2_value=float(v1[i])))
            e.close();del e,policy;clean()
            summary={k:dict(roots=sum(r['arm']==k for r in rows),mean_gap=float(np.mean([r['prefix_gap'] for r in rows if r['arm']==k]))) for k in models if any(r['arm']==k for r in rows)}
            atomic(OUT/'context_grafted_gap.json',dict(summary=summary,rows=rows,seconds=time.perf_counter()-start,
                selected_conditional=conditional,requested_roots=len(selected),
                interpretation='Candidate two-ply prefixes with identical fixed teacher suffix; exact BR within the larger restricted teacher tree. Utility units, not whole-game exploitability.'))
            event(stage='grafted_prefix_gap',arm=name,completed=summary[name]['roots'],requested=len(selected),mean_gap=summary[name]['mean_gap'])
        del teacher,tree,x,y;clean()
    atomic(OUT/'queue.json',dict(stage='complete',note='Matched supervision and stronger local-prefix best-response tests completed; no full policy promoted.'))
    event(stage='context_grafted_gap_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        old=read(OUT/'grafted_gap_launch.json');assert not(old and same(old))
        with (OUT/'grafted_gap.log').open('a') as f:
            q=subprocess.Popen([sys.executable,'-u','-m','scripts.check_pbs_context_grafted_gap'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True,env=dict(os.environ,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'))
        atomic(OUT/'grafted_gap_launch.json',identity(q.pid));print(q.pid)
    else:
        try:
            while same(read(OUT/'dense_decisions_launch.json')):time.sleep(5)
            assert read(OUT/'queue.json').get('stage')=='complete'
            atomic(OUT/'queue.json',dict(stage='grafted_gap',note='Twelve held-out prefixes, common deeper teacher tails, and full restricted-tree best responses.'))
            run()
        except BaseException:event(stage='failed',error=traceback.format_exc());atomic(OUT/'queue.json',dict(stage='failed',error=traceback.format_exc()));raise
