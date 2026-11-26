"""G50: same refitted opening/M; regularize only subsequent resolving gadgets."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse
import hashlib
import json
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
from scripts.control_pbs_leaf_study import atomic,identity,same,utc
from scripts.run_pbs_m_refit import ROOT,OUT as REFIT,read,sha

OUT=REFIT.parent/'gadget_regularization_20261125'
OPENING=REFIT/'refit/opening_4096'

def event(**kw):
    row=dict(utc=utc());row.update(kw);atomic(OUT/'status.json',row)
    with (OUT/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    receipt=read(OPENING/'complete.json');assert receipt
    source=REFIT/'refitted_M.pt';assert sha(source)==receipt['identity']['matrix_sha256']
    files=['scripts/pbs_regularized_gadget.py','scripts/run_pbs_gadget_regularization.py']
    info=dict(version=1,name='G50_refitted_M',opening=str(OPENING),opening_receipt=receipt,
        matrix_sha256=sha(source),alpha=.5,reference='previous played average, at handoff anchor',
        zero_reference_fallback='uniform factor; reported',later_updates=1024,later_extra_edges=65536,
        later_growth_stages=4,later_selection_updates=16,execution='commit_to_frontier',
        seeds='2026112400 + seat*1000003 + index*1009',prefixes=[0,1,2],
        control='Hybrid152k 256 rollouts, fixed coefficient 1',
        code={p:sha(ROOT/p) for p in files})
    previous=read(OUT/'manifest.json')
    if previous:assert previous==info,'Frozen G50 recipe changed'
    else:atomic(OUT/'manifest.json',info)
    for link,target in [(OUT/'refitted_M.pt',source),(OUT/'refit/opening_4096',OPENING)]:
        link.parent.mkdir(parents=True,exist_ok=True)
        if link.exists():assert link.resolve()==target.resolve()
        else:link.symlink_to(target,target_is_directory=target.is_dir())
    return info

def pause_previous():
    OUT.mkdir(parents=True,exist_ok=True)
    if read(OUT/'pause.json'):return read(OUT/'pause.json')
    owner=identity(read(REFIT/'owner.json')['pid'])
    assert 'scripts.queue_pbs_m_refit_precision' in owner['command']
    os.kill(owner['pid'],signal.SIGSTOP)
    worker=identity(read(REFIT/'worker.json')['pid'])
    assert any('scripts.run_pbs_m_refit'==s or 'scripts.rescore_pbs_refit_precision'==s for s in worker['command'])
    os.kill(worker['pid'],signal.SIGSTOP)
    for _ in range(200):
        if all(identity(p['pid'])['state'] in ('T','t') for p in (owner,worker)):break
        time.sleep(.01)
    else:raise RuntimeError('Previous evaluation failed to pause')
    receipt=dict(utc=utc(),owner=owner,worker=worker,prior_status=read(REFIT/'status.json'),
                 note='Both retained in memory; scored games and in-flight work preserved.')
    atomic(OUT/'pause.json',receipt);event(stage='previous_evaluation_paused')
    return receipt

def setup():
    from scripts import run_pbs_five_search as base
    import torch
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False
    base.SOURCE=REFIT/'refitted_M.pt'
    return base.setup()

def score(games):
    from scripts import run_pbs_large_overnight as scorer,pbs_large_search,pbs_sog_committed
    from scripts import run_pbs_five_search as source
    from scripts.pbs_regularized_gadget import RegularizedSearch,RegularizedPolicy
    prepare();source.SOURCE=REFIT/'refitted_M.pt'
    saved=read(OPENING/'complete.json')
    scorer.OUT=OUT/'refit';scorer.manifest=lambda:read(OUT/'manifest.json')
    scorer.plan_identity=lambda m,u:saved['identity'] if u==4096 else None
    scorer.event=event
    pbs_large_search.LargeChoiceSearch=RegularizedSearch
    pbs_sog_committed.CommittedPolicy=RegularizedPolicy
    scorer.score(4096,games=games)

def precision():
    from scripts import rescore_pbs_refit_precision as rescore
    rescore.OUT=OUT
    return rescore.run('refit')

def smoke():
    import numpy as np
    import torch
    from scripts import run_pbs_c4_hybrid as loader
    from scripts.pbs_regularized_gadget import RegularizedPolicy,RegularizedSearch
    from scripts.pbs_sog_committed import CommittedPolicy
    from scripts.pbs_large_search import LargeChoiceSearch
    prepare();started=time.perf_counter()
    d,t,c,net=setup();loader.OUT=OUT
    plan=loader.native_plan(OPENING,read(OPENING/'complete.json')['identity'])
    reports=[]
    with torch.no_grad():
        # Both real 246-hand orientations, and two full production solves each.
        for seat in (0,1):
            hs=[h for h,n in plan.index.items() if int(plan.degrees[n])==0 and h and
                h.bit_length()<t.shape[-1]-13 and h.bit_count()%2==seat]
            if not hs:hs=[h|(1<<h.bit_length()) for h,n in plan.index.items() if h and
                int(plan.degrees[n])==0 and h.bit_length()<t.shape[-1]-14 and (h.bit_count()+1)%2==seat]
            h=min(hs,key=lambda z:(z.bit_length(),z))
            timings=[];rows=[]
            for alpha in (1.,.5):
                search=RegularizedSearch(d,t,net,alpha=alpha,updates=1024,extra_edges=65536,passes=4,
                    selection_updates=16,progress=lambda r:event(stage='validating_handoff',seat=seat,alpha=alpha,**r))
                p=RegularizedPolicy(search,seat,plan.block(seat),max_blocks=4)
                began=time.perf_counter();value=p.tensor_probabilities([h],seat)
                torch.cuda.synchronize();timings.append(time.perf_counter()-began);rows.append(value.clone())
                assert torch.isfinite(value).all() and value.min()>=0
                torch.testing.assert_close(value.sum(-1),torch.ones_like(value.sum(-1)),rtol=2e-5,atol=2e-6)
                assert (value[:,:,1:h.bit_length()+1]==0).all()
                n=p.solves;torch.testing.assert_close(p.tensor_probabilities([h],seat),value,rtol=0,atol=0)
                assert p.solves==n
                reports.append(dict(seat=seat,alpha=alpha,history=str(h),seconds=timings[-1],
                                    solves=p.solves,metrics=p.block(h).metrics))
                del p,search;torch.cuda.empty_cache()
            event(stage='handoff_validated',seat=seat,history=str(h),seconds=timings,
                  policy_max_change=float((rows[0]-rows[1]).abs().max()))
    result=dict(passed=True,utc=utc(),reports=reports,seconds=time.perf_counter()-started,
                peak_gib=torch.cuda.max_memory_allocated()/2**30)
    atomic(OUT/'smoke.json',result);event(stage='smoke_complete',**result)

def supervise():
    import fcntl
    prepare();assert read(OUT/'smoke.json').get('passed'),'Production smoke required'
    assert read(OUT/'tests.json').get('passed'),'CPU/CUDA gates required'
    lock=(OUT/'owner.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    atomic(OUT/'owner.json',dict(pid=os.getpid(),utc=utc()))
    def child(args,task):
        with (OUT/f'{task}.log').open('a') as f:
            p=subprocess.Popen([sys.executable,'-u','-m','scripts.run_pbs_gadget_regularization',*args],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f)
        atomic(OUT/'worker.json',dict(pid=p.pid,task=task,utc=utc()))
        if p.wait():raise RuntimeError(f'{task} failed; completed records retained')
    for target in (16,64,128,256):
        atomic(OUT/'queue.json',dict(stage='evaluating',target=target,targets=[16,64,128,256],
            prefixes=[0,1,2],utc=utc(),opening='reused exactly',alpha=.5))
        child(['--score',str(target)],'score')
        child(['--precision'],'precision')
    atomic(OUT/'queue.json',dict(stage='complete',target=256,utc=utc()))
    event(stage='complete',note='G50 scored at 256 per seat/panel. Previous evaluation remains preserved.')

def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true')
    p.add_argument('--pause-previous',action='store_true');p.add_argument('--smoke',action='store_true')
    p.add_argument('--score',type=int);p.add_argument('--precision',action='store_true')
    p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.pause_previous:pause_previous()
    elif a.prepare:print(json.dumps(prepare()))
    elif a.smoke:smoke()
    elif a.score:score(a.score)
    elif a.precision:precision()
    elif a.launch:
        prepare()
        with (OUT/'queue.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u','-m','scripts.run_pbs_gadget_regularization'],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
        print(child.pid)
    else:supervise()

if __name__=='__main__':
    try:main()
    except BaseException:
        OUT.mkdir(parents=True,exist_ok=True);event(stage='failed',error=traceback.format_exc());raise
