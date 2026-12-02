"""Supervise the frozen campaign, then extend G0 to 256/seat.

The original scorer and its fingerprinted wrapper remain unchanged. This
module owns scheduling/recovery only; completed trajectory files are reused.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import gc
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
from scripts.control_pbs_frozen_matrix import ROOT, OUT
from scripts.control_pbs_leaf_study import atomic, identity, same, utc
from scripts import focus_pbs_frozen_matrix as focus

STATE = OUT/'topup_supervisor.json'
TARGET = 256
MAX_RETRIES = 2


def read(p):
    return json.loads(p.read_text()) if p.exists() else {}


def extended_schedule():
    s = focus.schedule()
    return dict(s, version=2, g0_targets=[16,32,64,128,192,256],
        note='Six selected existing pairs to 128/seat, then G0 versus C4/G100/G50/H152 and own D1 N=0/1/2 through 256/seat; exact-opening ordinary-D1 replay at each checkpoint. Saved openings are reused.')


def panel_complete(folder, target):
    return all((folder/'records'/f'p{s+1}_{i:07d}.json').exists()
               for s in (0,1) for i in range(target))


def stage_complete(stage):
    target = 128 if stage == 'focus' else TARGET
    pairs = focus.FOCUS+focus.G0_PAIRS if stage == 'focus' else focus.G0_PAIRS
    return (all(panel_complete(OUT/'matches'/'__'.join(p), target) for p in pairs)
        and all(panel_complete(focus.G0_OUT/f'refit/eval_4096/n{n}',target) for n in (0,1,2))
        and (OUT/('topup_complete.json' if stage=='topup' else 'status.json')).exists()
        and (stage=='topup' or read(OUT/'status.json').get('stage')=='complete'))


def refresh_attacker_summaries(target):
    from scripts.run_pbs_minraise_d1 import records, summarize
    for n in (0,1,2):
        folder=focus.G0_OUT/f'refit/eval_4096/n{n}'
        rows=[records(folder,s) for s in (0,1)]
        complete=min(map(len,rows))
        scored=max((v for v in (16,32,64,128,192,256) if v<=complete),default=0)
        result=summarize([rs[:scored] for rs in rows],target)
        result.update(prefix=n,scored_per_seat=scored,completed=list(map(len,rows)),utc=utc())
        atomic(folder/'result.json',result)


def preflight():
    from scripts import run_pbs_frozen_matrix as q
    # No policy construction / GPU allocation. Verify all immutable identities.
    q.manifest()
    focus.install_g0(q)
    assert read(OUT/'focus_validation.json').get('passed')
    assert read(focus.G0_OUT/'smoke.json').get('passed')
    assert shutil.disk_usage(OUT).free > 2*2**30, 'Less than 2 GiB free'
    keys=[q.task(p,s,i) for p in q.PAIRS for s in (0,1) for i in (0,127)]
    q.PAIRS += focus.G0_PAIRS
    assert keys == [q.task(p,s,i) for p in q.PAIRS[:-4] for s in (0,1) for i in (0,127)]
    # Tail records must be contiguous: recovery skips only completed samples.
    from scripts.run_pbs_minraise_d1 import records
    for n in (0,1,2):
        for s in (0,1): records(focus.G0_OUT/f'refit/eval_4096/n{n}',s)
    return dict(passed=True,utc=utc(),disk_free_gib=shutil.disk_usage(OUT).free/2**30,
        recipe='unchanged frozen manifests',target=TARGET,new_openings=False,
        g0_full_size_smoke=read(focus.G0_OUT/'smoke.json'))


def run_topup():
    import fcntl
    import torch
    from scripts import run_pbs_frozen_matrix as q
    from scripts.pbs_hybrid_rollout_controls import HybridRolloutControls
    lock=(OUT/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert torch.cuda.is_available(), 'CUDA is unavailable; no CPU fallback'
    assert shutil.disk_usage(OUT).free > 2*2**30, 'Less than 2 GiB free'
    q.manifest(); Policies=focus.install_g0(q);q.PAIRS += focus.G0_PAIRS
    atomic(OUT/'worker.json',dict(pid=os.getpid(),utc=utc()))
    original=q.publish
    def publish():
        refresh_attacker_summaries(TARGET)
        rows=original();data=read(OUT/'result.json')
        for row in data['pairs']:
            pair=(row['left'],row['right'])
            row['allocation']=('G0 to 256/seat' if pair in focus.G0_PAIRS else
                'focused to 128/seat' if pair in focus.FOCUS else 'retained; no more games')
        data.update(schedule=extended_schedule(),
            g0_attackers=[read(focus.G0_OUT/f'refit/eval_4096/n{n}/result.json') for n in (0,1,2)],
            g0_precision=read(focus.G0_OUT/'precision/refit/result.json'))
        atomic(OUT/'result.json',data);return rows
    q.publish=publish
    q.CONTEXT.update(phase='G0 top-ups',target=TARGET)
    q.event(stage='loading_frozen_policies');publish()
    policies=Policies(q.event)
    control=HybridRolloutControls(policies.hybrid,policies.t,counts=(256,1024),
        seed=261126,inference_rows=65536,action_chunk=256)
    focus.g0_smoke(policies,q.event)
    for target in (192,256):
        for pair in focus.G0_PAIRS:
            q.CONTEXT.update(phase='G0 matrix top-up',target=target,pair=' / '.join(pair))
            for begin in range(0,target,32):
                assert shutil.disk_usage(OUT).free > 2*2**30, 'Less than 2 GiB free'
                tasks=[q.task(pair,s,i) for i in range(begin,min(begin+32,target)) for s in (0,1)
                       if not q.path(pair,s,i).exists()]
                if tasks:q.cohort(tasks,policies,control)
        focus.score_attackers(policies,target,q)
        q.CONTEXT.update(phase='G0 exact-opening replay',target=target)
        q.event(stage='g0_precision')
        # Precision reuses the opening and completed tails, adding no games.
        from scripts import rescore_pbs_refit_precision as precision
        precision.OUT=focus.G0_OUT;precision.run('refit')
        publish();gc.collect();torch.cuda.empty_cache()
    atomic(OUT/'topup_complete.json',dict(utc=utc(),target=TARGET))
    q.CONTEXT.clear();q.event(stage='complete',note='Focused matrix 128/seat; all G0 panels 256/seat, including exact-opening ordinary D1.')
    publish()


def recoverable(error):
    # Numerical/identity assertions must not be retried blindly.
    if any(s in error for s in ('AssertionError','Frozen matrix recipe changed','Frozen G0 recipe changed')):
        return False
    return any(s in error.lower() for s in ('out of memory','cuda error','cublas','cudnn',
        'resource temporarily unavailable','interrupted system call','worker exited without completion'))


def spawn(stage):
    module='scripts.focus_pbs_frozen_matrix' if stage=='focus' else 'scripts.topup_pbs_frozen_matrix'
    env=dict(os.environ,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    with (OUT/'worker.log').open('a') as f:
        p=subprocess.Popen([sys.executable,'-u','-m',module,'--worker'],cwd=ROOT,env=env,
            stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
    child=identity(p.pid);atomic(OUT/'worker.json',dict(pid=p.pid,utc=utc()))
    return child


def supervise():
    import fcntl
    with (OUT/'topup_supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        supervise_locked()


def supervise_locked():
    state=read(STATE);state.update(supervisor=identity(os.getpid()),schedule=extended_schedule())
    child=state['child'];stage=state.get('phase','focus');retries=state.get('retries',0)
    while True:
        state.update(utc=utc(),phase=stage,retries=retries,child=child,
            disk_free_gib=shutil.disk_usage(OUT).free/2**30)
        if same(child):
            state['state']='watching';state['last_worker_event']=read(OUT/'status.json').get('utc')
            atomic(STATE,state);time.sleep(30);continue
        if stage_complete(stage):
            if stage=='topup':
                state.update(state='complete',utc=utc());atomic(STATE,state);return
            stage='topup';retries=0
        else:
            error=read(OUT/'status.json').get('error') or 'worker exited without completion'
            if retries>=MAX_RETRIES or not recoverable(error):
                state.update(state='blocked',error=error,utc=utc());atomic(STATE,state);return
            retries+=1
            state.update(state='recovering',error=error,retries=retries,utc=utc());atomic(STATE,state)
            time.sleep(30)
        if shutil.disk_usage(OUT).free < 2*2**30:
            state.update(state='blocked',error='Less than 2 GiB free; no artifacts deleted',utc=utc())
            atomic(STATE,state);return
        # The old worker has exited. The new worker also acquires the same lock.
        child=spawn(stage)
        state.update(child=child,phase=stage,retries=retries,state='watching',utc=utc());atomic(STATE,state)


def launch():
    old=read(STATE)
    if old.get('supervisor') and same(old['supervisor']):
        print(json.dumps(old));return
    validation=preflight();atomic(OUT/'topup_validation.json',validation)
    child=identity(read(OUT/'worker.json')['pid'])
    assert same(child) and 'scripts.focus_pbs_frozen_matrix' in child['command'],child
    state=dict(utc=utc(),state='queued',phase='focus',child=child,retries=0,schedule=extended_schedule())
    atomic(STATE,state)
    with (OUT/'topup_supervisor.log').open('a') as f:
        p=subprocess.Popen([sys.executable,'-u','-m','scripts.topup_pbs_frozen_matrix','--supervise'],
            cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
    print(json.dumps(dict(supervisor_pid=p.pid,adopted_worker=child['pid'],schedule=extended_schedule(),validation=validation)))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true')
    p.add_argument('--supervise',action='store_true');p.add_argument('--worker',action='store_true')
    p.add_argument('--preflight',action='store_true');a=p.parse_args()
    if a.preflight:print(json.dumps(preflight()))
    if a.launch:launch()
    if a.supervise:
        try:supervise()
        except BaseException:
            state=read(STATE);state.update(state='failed',error=traceback.format_exc(),utc=utc());atomic(STATE,state);raise
    if a.worker:
        try:run_topup()
        except BaseException:
            from scripts import run_pbs_frozen_matrix as q
            q.event(stage='failed',error=traceback.format_exc());raise
