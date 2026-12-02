"""Finite serialized study with automatic resumption of the G0 N=2 top-up."""
import argparse
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
from scripts.run_pbs_m_structure import ROOT,LAB,OUT,read,atomic,event,sha
from scripts.control_pbs_leaf_study import identity,same,utc


def child(args,label):
    event(stage='starting_task',task=label)
    with (OUT/f'{label}.log').open('a') as log:
        p=subprocess.Popen([sys.executable,'-u',*args],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
    atomic(OUT/'worker.json',dict(pid=p.pid,task=label,utc=utc()))
    code=p.wait()
    if code:raise RuntimeError(f'{label} failed with exit {code}; see {label}.log; completed outputs retained')


def run(fit_updates,score_only=False,games=16):
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    atomic(OUT/'owner.json',identity(os.getpid()))
    if score_only:
        # Reuse frozen models/openings and append missing game indices only.
        # Do not rerun fitting, timing, or builds: they define policy identity.
        arms=['dense','rank16','ranges']
        from scripts.run_pbs_m_structure import policy_identity
        for arm in arms:
            assert read(OUT/arm/'opening/complete.json')['identity']==policy_identity(arm)
        atomic(OUT/'queue.json',dict(stage='policy_topup',arms=arms,games_per_seat=games,prefixes=[0,2],
            note=f'Precision top-up to {games}/seat for all three frozen M policies, own D1 and minraise-two then D1. Existing openings and completed games reused; no refitting.'))
        for arm in arms:
            child(['-m','scripts.run_pbs_m_structure','score','--arm',arm,'--games',str(games)],f'topup_{arm}_{games}')
        atomic(OUT/'queue.json',dict(stage='complete',arms=arms,games_per_seat=games,prefixes=[0,2],
            note=f'All three frozen policies scored to {games}/seat. Finite top-up complete; no old queue resumes.'))
        event(stage='complete')
        return
    old=LAB/'frozen_matrix_20261126'
    worker=read(old/'n2_only_worker.json')
    stopped=False
    try:
        if same(worker):
            assert 'scripts.finish_pbs_g0_n2' in worker['command']
            os.kill(worker['pid'],signal.SIGSTOP);stopped=True
            for _ in range(200):
                if identity(worker['pid'])['state'] in ('T','t'):break
                time.sleep(.1)
            else:raise RuntimeError('G0 pause did not complete')
            atomic(OUT/'paused_g0.json',dict(worker=worker,utc=utc(),reason='Finite M validation/fitting; automatically resumed in finally'))
        else:
            assert (old/'n2_only_complete.json').exists(),'G0 is not alive and has not completed'
        atomic(OUT/'queue.json',dict(stage='preflight',note='Finite M fitting and GPU checks; G0 N=2 is paused in memory and will resume immediately afterward.'))
        child(['tests/check_pbs_m_structure_gpu.py'],'correctness')
        child(['-m','scripts.run_pbs_m_structure','fit','--fit-updates',str(fit_updates)],'fit')
        child(['-m','scripts.run_pbs_m_structure','smoke'],'smoke')
    finally:
        if stopped and same(worker):
            os.kill(worker['pid'],signal.SIGCONT)
            atomic(OUT/'resumed_g0.json',dict(worker=worker,utc=utc()))
    atomic(OUT/'queue.json',dict(stage='waiting_for_g0',note='Fits/checks complete. Only G0 N=2 finishes before uniform-four policy builds and small evaluation panels.'))
    while not (old/'n2_only_complete.json').exists():
        if not same(worker):raise RuntimeError('G0 stopped before completing; do not overlap or silently skip it')
        time.sleep(15)
    # The complete receipt is written just before the worker exits/releases CUDA.
    while same(worker):time.sleep(1)
    smoke=read(OUT/'smoke.json')
    rates={r['arm']:r['seconds_per_update'] for r in smoke['timing'] if r['last']==-1}
    if rates['ranges']*4096>1200:
        raise RuntimeError('Range opening exceeds 20-minute budget; review/optimize before building')
    fits=read(OUT/'fit_summary.json')
    compact=min(('rank16','rank64','features'),key=lambda k:fits[k]['best']['selection'])
    arms=['dense',compact,'ranges']
    atomic(OUT/'queue.json',dict(stage='policy_screen',arms=arms,games_per_seat=16,prefixes=[0,2],
        note=f'Finite policy screen: dense, {compact}, ranges. Each gets a cached uniform-four opening and 16 trajectories per seat against own D1 and minraise-two then D1.'))
    for arm in arms:
        child(['-m','scripts.run_pbs_m_structure','build','--arm',arm],f'build_{arm}')
        child(['-m','scripts.run_pbs_m_structure','score','--arm',arm,'--games','16'],f'score_{arm}')
    atomic(OUT/'queue.json',dict(stage='complete',arms=arms,note='Finite screen complete. No indefinite training or old evaluation queues resume.'))
    event(stage='complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true')
    p.add_argument('--replace-waiting',action='store_true');p.add_argument('--fit-updates',type=int,default=20000)
    p.add_argument('--score-only',action='store_true');p.add_argument('--games',type=int,default=16);a=p.parse_args()
    assert a.games>0
    OUT.mkdir(parents=True,exist_ok=True)
    if a.launch:
        current=read(OUT/'launch.json')
        if current and same(current):
            if not a.replace_waiting:raise RuntimeError('Study already running')
            assert read(OUT/'queue.json')['stage']=='waiting_for_g0'
            children=Path(f'/proc/{current["pid"]}/task/{current["pid"]}/children').read_text().strip()
            assert not children,'Cannot replace an owner with active GPU children'
            os.kill(current['pid'],signal.SIGTERM)
            while same(current):time.sleep(.1)
            atomic(OUT/'replaced_waiting_owner.json',dict(owner=current,utc=utc()))
        with (OUT/'queue.log').open('a') as log:
            command=[sys.executable,'-u','-m','scripts.queue_pbs_m_structure','--fit-updates',str(a.fit_updates)]
            if a.score_only:command+=['--score-only','--games',str(a.games)]
            proc=subprocess.Popen(command,cwd=ROOT,
                env=dict(os.environ,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'),
                stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        atomic(OUT/'launch.json',identity(proc.pid));print(proc.pid)
    else:
        try:run(a.fit_updates,a.score_only,a.games)
        except BaseException:
            atomic(OUT/'queue.json',dict(stage='failed',error=traceback.format_exc(),note='Completed progress retained; G0 resumed if it was paused.'))
            event(stage='failed',error=traceback.format_exc());raise
