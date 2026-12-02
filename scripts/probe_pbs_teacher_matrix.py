"""Time and validate dense teacher supervision on a few solved PBSs."""
import argparse
import os
import subprocess
import sys
import time
import traceback
import torch
from scripts.run_pbs_context_research import ROOT,OUT,setup,atomic,event,clean,read
from scripts.pbs_large_search import LargeChoiceSearch
from scripts.pbs_teacher_payoff_matrix import extract
from scripts.control_pbs_leaf_study import identity,same


@torch.no_grad()
def run():
    d,t,c,net=setup();rows=torch.load(OUT/'range_rows.pt',map_location='cpu',weights_only=False)
    result=[];folder=OUT/'dense_teacher_probe';folder.mkdir(exist_ok=True)
    for actor in (0,1):
        anchor=next(r['anchor'] for r in rows if r['actor']==actor and 15<=r['last']<=35)
        selected=[r for r in rows if r['anchor']==anchor];x=torch.stack([r['x'] for r in selected]).to(d);y=torch.stack([r['y'] for r in selected]).to(d)
        torch.cuda.synchronize();start=time.perf_counter()
        q=LargeChoiceSearch(d,t,net,updates=1024,extra_edges=16384,passes=2,selection_updates=16).solve(selected[0]['history'],x,y)
        torch.cuda.synchronize();solve_seconds=time.perf_counter()-start;start=time.perf_counter()
        payoff,check=extract(q,net);torch.cuda.synchronize();extract_seconds=time.perf_counter()-start
        mass=(y@d.T,x@d)
        v0=torch.bmm(payoff*d,y[:,:,None]).squeeze(-1)/mass[0].clamp_min(1e-30)
        v1=-torch.bmm(x[:,None],payoff*d).squeeze(1)/mass[1].clamp_min(1e-30)
        expected=[q.values[s][:,0]/mass[s].clamp_min(1e-30) for s in (0,1)]
        errors=[]
        for actual,target in zip((v0,v1),expected):
            torch.testing.assert_close(actual,target,atol=5e-5,rtol=5e-4);errors.append(float((actual-target).abs().max()))
        # Compact storage is assessed against exactly the same contraction.
        half=payoff.half().float();hv0=torch.bmm(half*d,y[:,:,None]).squeeze(-1)/mass[0].clamp_min(1e-30)
        joint=(x*mass[0]).sum(1);post=x*mass[0]/joint[:,None]
        half_error=float(((hv0-v0).square()*post).sum(1).mean().sqrt())
        metrics=dict(actor=actor,last=selected[0]['last'],rows=len(selected),edges=q.e.tree.e,
            solve_seconds=solve_seconds,extract_seconds=extract_seconds,normalized_max_error=max(errors),
            float16_posterior_rmse=half_error,bytes_per_pbs=payoff[0].numel()*2,**check)
        torch.save(dict(rows=selected,payoff_p1=payoff.cpu(),metrics=metrics),folder/f'actor{actor}.pt')
        result.append(metrics);atomic(OUT/'dense_teacher_probe.json',dict(passed=True,results=result,
            interpretation='Dense payoff supervision for these frozen approximate teacher policies. Not independent observations or equilibria at other ranges.'))
        event(stage='dense_teacher_matrix',**metrics)
        del q,payoff,x,y;clean()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        old=read(OUT/'dense_teacher_launch.json');assert not(old and same(old))
        with (OUT/'dense_teacher.log').open('a') as f:
            q=subprocess.Popen([sys.executable,'-u','-m','scripts.probe_pbs_teacher_matrix'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True,env=dict(os.environ,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'))
        atomic(OUT/'dense_teacher_launch.json',identity(q.pid));print(q.pid)
    else:
        try:
            while same(read(OUT/'bayesian_speed_launch.json')):time.sleep(5)
            assert read(OUT/'queue.json').get('stage')=='complete'
            atomic(OUT/'queue.json',dict(stage='dense_teacher',note='Check dense hand-pair teacher targets from grouped strategy-reach products.'))
            run()
            atomic(OUT/'queue.json',dict(stage='complete',note='Finite continuation/data diagnostics complete; all results preserved, no large run launched.'))
            event(stage='context_research_complete')
        except BaseException:event(stage='failed',error=traceback.format_exc());atomic(OUT/'queue.json',dict(stage='failed',error=traceback.format_exc()));raise
