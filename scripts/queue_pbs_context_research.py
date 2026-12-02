"""Finite architecture screen; saved checkpoints and data survive interruption."""
import argparse
import fcntl
import os
import subprocess
import sys
import signal
import time
import traceback
from scripts.run_pbs_context_research import ROOT,OUT,atomic,event
from scripts.control_pbs_leaf_study import identity,same


def run():
    lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    atomic(OUT/'owner.json',identity(os.getpid()))
    for name,args in [('prior_fit',['fit','--steps','4000','--tag','prior']),
                      ('range_teacher',['collect']),
                      ('multirange_fit',['fit','--steps','8000','--tag','multirange'])]:
        atomic(OUT/'queue.json',dict(stage=name,note='Small GPU model screen; no full opening builds yet.'))
        with (OUT/f'{name}.log').open('a') as log:
            child=subprocess.Popen([sys.executable,'-u','-m','scripts.run_pbs_context_research',*args],
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
        atomic(OUT/'worker.json',dict(identity(child.pid),task=name))
        code=child.wait()
        if code:raise RuntimeError(f'{name} exited {code}; saved results retained')
    atomic(OUT/'queue.json',dict(stage='complete',note='Finite screen completed; review before promoting policies.'))
    event(stage='screen_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--restart',action='store_true');a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if a.launch:
        from scripts.run_pbs_m_structure import read
        previous=read(OUT/'launch.json')
        if previous and same(previous) and a.restart:
            worker=read(OUT/'worker.json')
            assert 'scripts.queue_pbs_context_research' in previous['command']
            assert not worker or 'scripts.run_pbs_context_research' in worker['command']
            os.kill(previous['pid'],signal.SIGTERM)
            while same(previous):time.sleep(.1)
            if worker and same(worker):
                os.kill(worker['pid'],signal.SIGTERM)
                while same(worker):time.sleep(.1)
            atomic(OUT/'restart.json',dict(owner=previous,worker=worker,reason='Preserve completed batches; restore CUDA graphs for teacher convergence probes'))
        assert not (previous and same(previous)),'Already running'
        with (OUT/'queue.log').open('a') as log:
            q=subprocess.Popen([sys.executable,'-u','-m','scripts.queue_pbs_context_research'],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True,
                env=dict(os.environ,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'))
        atomic(OUT/'launch.json',identity(q.pid));print(q.pid)
    else:
        try:run()
        except BaseException:
            atomic(OUT/'queue.json',dict(stage='failed',error=traceback.format_exc()));event(stage='failed',error=traceback.format_exc());raise
