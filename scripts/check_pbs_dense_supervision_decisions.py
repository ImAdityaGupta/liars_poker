"""Reuse saved float32 decision references for the supervision comparison."""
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
from scripts.pbs_large_tree import LargeTree
from scripts.control_pbs_leaf_study import identity,same


@torch.no_grad()
def run():
    d,t,c,original=setup();fits=read(OUT/'dense_supervision_fit.json')
    # Predeclared: vector control, dense matrix, best conditional matrix by the
    # same held-out criterion. No new teacher solves or baseline re-evaluation.
    conditional=min(('row2_matrix','global4_matrix'),key=lambda k:fits[k]['best']['metrics']['weighted_rmse'])
    references=[]
    for path in sorted((OUT/'fresh_decisions').glob('teacher_*.pt')):
        references+=torch.load(path,map_location='cpu',weights_only=False)
    assert references
    groups={}
    for r in references:groups.setdefault((r['actor'],r['last']),[]).append(r)
    original_result=read(OUT/'bayesian_fresh_decisions.json')
    summary={'original':original_result['summary']['original']};all_rows=[r for r in original_result['rows'] if r['arm']=='original']
    for name in ('dense_vector','dense_matrix',conditional):
        net=load_context(OUT/'dense_supervision'/f'{name}.pt',d,t,c)
        cls=ContextEngine if isinstance(net,ContextM) else LargeChoiceEngine
        scores=[];start=time.perf_counter()
        for (s,last),items in sorted(groups.items()):
            tree=LargeTree(t.shape[-1],last,s,d.device,2,[])
            x=torch.stack([r['x'] for r in items]).to(d);y=torch.stack([r['y'] for r in items]).to(d)
            e=cls(tree,d,t,len(items),net=net,graph=True);e.compile(x,y);e.advance(512)
            p=e.average()[s];edges=torch.arange(int(tree.offsets[0]),int(tree.offsets[0]+tree.degrees[0]),device=d.device)
            root=p[:,tree.local[edges]].transpose(1,2);own,other=(x,y) if s==0 else (y,x)
            w=own*(other@d.T);w/=w.sum(1,keepdim=True)
            for i,row in enumerate(items):
                assert row['root_q'].dtype==torch.float32
                assert torch.equal(tree.column[edges].cpu(),row['root_columns'])
                rq=row['root_q'].to(d);rp=row['root_policy'].to(d)
                rec=dict(arm=name,history=str(row['history']),last=last,actor=s,ply=row['ply'],
                    root_regret=float(((rq.max(1).values-(root[i]*rq).sum(1))*w[i]).sum()),
                    teacher_root_regret=float(((rq.max(1).values-(rp*rq).sum(1))*w[i]).sum()))
                scores.append(rec);all_rows.append(rec)
            event(stage='dense_supervision_decision',arm=name,completed=len(scores),requested=len(references))
            e.close();del e,tree,p,x,y;clean()
        summary[name]=dict(roots=len(scores),mean_root_regret=float(np.mean([r['root_regret'] for r in scores])),seconds=time.perf_counter()-start)
        atomic(OUT/'dense_supervision_decisions.json',dict(summary=summary,rows=all_rows,selected_conditional=conditional,
            interpretation='Same 24 saved held-out float32 teacher action references; no new teacher solve, no whole-game policy claim.'))
        del net;clean()
    atomic(OUT/'queue.json',dict(stage='complete',note='Matched supervision fitting and local decisions completed; no old queue resumed.'))
    event(stage='dense_supervision_decisions_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        old=read(OUT/'dense_decisions_launch.json');assert not(old and same(old))
        with (OUT/'dense_decisions.log').open('a') as f:
            q=subprocess.Popen([sys.executable,'-u','-m','scripts.check_pbs_dense_supervision_decisions'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True,env=dict(os.environ,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'))
        atomic(OUT/'dense_decisions_launch.json',identity(q.pid));print(q.pid)
    else:
        try:
            while same(read(OUT/'dense_supervision_launch.json')):time.sleep(5)
            assert read(OUT/'queue.json').get('stage')=='complete'
            atomic(OUT/'queue.json',dict(stage='dense_supervision_decisions',note='Reuse existing 24-root decision references for the three supervision candidates.'))
            run()
        except BaseException:event(stage='failed',error=traceback.format_exc());atomic(OUT/'queue.json',dict(stage='failed',error=traceback.format_exc()));raise
