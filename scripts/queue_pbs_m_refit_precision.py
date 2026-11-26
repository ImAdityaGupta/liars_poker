"""Adopt preserved refit scorer; add cheap precision passes at batch boundaries."""
import argparse
import os
import signal
import subprocess
import sys
import time
import traceback
from scripts.control_pbs_leaf_study import atomic, identity, same, utc
from scripts.run_pbs_m_refit import ROOT, OUT, prepare, read, event
from scripts.queue_pbs_m_refit_only import stop, exited, counts


def supervise():
    import fcntl
    prepare()
    path=OUT/'precision_queue_takeover.json'
    receipt=read(path)
    if not receipt:
        paused=read(OUT.parent/'opening_precision_20261125/pause.json')
        owner,worker=paused['paused']
        assert same(owner) and identity(owner['pid'])['state'] in ('T','t')
        assert 'scripts.queue_pbs_m_refit_only' in owner['command']
        assert same(worker) or min(counts())>=64
        receipt=dict(utc=utc(),old_owner=owner,adopted=worker,adopted_target=64,
                     reason='Resume refit evaluation with exact-opening ordinary-D1 estimator')
        atomic(path,receipt)
    stop(receipt['old_owner'])
    lock=(OUT/'owner.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    atomic(OUT/'owner.json',dict(pid=os.getpid(),module=__name__,utc=utc()))
    def publish(stage,target):
        atomic(OUT/'queue.json',dict(stage=stage,arms=['refit'],games_per_panel=target,
            targets=[64,128,256],prefixes=[0,1,2],cancelled_arms=['control'],
            ordinary_d1_estimator='exact opening + CALL baseline + suffix controls',
            prefix_estimator='existing integrated-hands action controls',utc=utc()))
    def child(module,args,task):
        event(stage='starting_worker',arm='refit',task=task)
        with (OUT/f'{task}.log').open('a') as log:
            worker=subprocess.Popen([sys.executable,'-u','-m',module,*args],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=log,stderr=log)
        atomic(OUT/'worker.json',dict(pid=worker.pid,task=task,utc=utc()))
        code=worker.wait()
        if code:raise RuntimeError(f'{task} failed ({code}); all scored games and cached replays retained')
    worker=receipt['adopted']
    publish('evaluating',64)
    if same(worker):
        os.kill(worker['pid'],signal.SIGCONT)
        atomic(OUT/'worker.json',dict(pid=worker['pid'],task='score_refit_adopted',utc=utc()))
        event(stage='evaluation_resumed',arm='refit',task='score_refit_adopted',requested=64)
    while not exited(worker):time.sleep(5)
    if min(counts())<64:raise RuntimeError('Preserved scorer stopped before 64; saved progress retained')
    for target in (64,128,256):
        if min(counts())<target:
            publish('evaluating',target)
            child('scripts.run_pbs_m_refit',['--score','refit','--games',str(target)],'score_refit')
            assert min(counts())>=target
        publish('integrating_opening',target)
        child('scripts.rescore_pbs_refit_precision',['--policy','refit'],'precision_refit')
        # Historical rescoring is a one-time saved-data pass; no new games/search.
        for policy in ('historical_8192','historical_4096'):
            if not (OUT/'precision'/policy/'result.json').exists():
                child('scripts.rescore_pbs_refit_precision',['--policy',policy],'precision_'+policy)
    publish('complete',256)
    event(stage='complete',note='Refit 256 per seat/prefix; ordinary-D1 exact-opening estimates updated. Other queues remain paused.')


def probe():
    """Brief validation pass, with guaranteed resumption of the preserved scorer."""
    saved=read(OUT.parent/'opening_precision_20261125/pause.json')
    worker=saved['paused'][1]
    assert same(worker)
    os.kill(worker['pid'],signal.SIGSTOP)
    try:
        for _ in range(200):
            if identity(worker['pid'])['state'] in ('T','t'):break
            time.sleep(.01)
        else:raise RuntimeError('Scorer did not pause for precision validation')
        event(stage='validating_exact_opening_estimator',arm='refit')
        subprocess.run([sys.executable,'-u','-m','scripts.rescore_pbs_refit_precision'],cwd=ROOT,check=True)
    finally:
        if same(worker):os.kill(worker['pid'],signal.SIGCONT)
        event(stage='evaluation_resumed',arm='refit',task='score_refit_adopted',requested=64)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--launch',action='store_true')
    parser.add_argument('--probe',action='store_true');a=parser.parse_args()
    if a.probe:probe()
    elif a.launch:
        with (OUT/'queue_refit_precision.log').open('a') as log:
            child=subprocess.Popen([sys.executable,'-u','-m','scripts.queue_pbs_m_refit_precision'],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        print(child.pid)
    else:
        try:supervise()
        except BaseException:
            event(stage='failed',error=traceback.format_exc());raise
