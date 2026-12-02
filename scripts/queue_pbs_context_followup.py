"""Wait for the data screen, then run finite focused fits and local decisions."""
import argparse
import os
import subprocess
import sys
import time
import traceback
from scripts.run_pbs_context_research import ROOT,OUT,atomic,event,read
from scripts.control_pbs_leaf_study import identity,same


def run():
    owner=read(OUT/'launch.json')
    while owner and same(owner):time.sleep(10)
    assert read(OUT/'queue.json').get('stage')=='complete','Data screen did not complete'
    for name,args in [('focused_fit',['-m','scripts.run_pbs_context_research','fit','--steps','4000','--tag','range_focus',
                                    '--range-focus','--arms','dense_aux','row2_aux']),
                      ('local_decisions',['-m','scripts.check_pbs_context_decisions'])]:
        atomic(OUT/'queue.json',dict(stage=name,note='Finite data-focused follow-up and held-out local decisions; no full policy builds yet.'))
        with (OUT/f'{name}.log').open('a') as log:
            q=subprocess.Popen([sys.executable,'-u',*args],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
        atomic(OUT/'followup_worker.json',dict(identity(q.pid),task=name))
        code=q.wait()
        if code:raise RuntimeError(f'{name} exited {code}; completed progress retained')
    atomic(OUT/'queue.json',dict(stage='complete',note='Data/architecture/local-decision screen complete; review before policy promotion.'))
    event(stage='local_screen_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        old=read(OUT/'followup_launch.json');assert not (old and same(old)),'Follow-up already active'
        with (OUT/'followup.log').open('a') as log:
            q=subprocess.Popen([sys.executable,'-u','-m','scripts.queue_pbs_context_followup'],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True,
                env=dict(os.environ,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'))
        atomic(OUT/'followup_launch.json',identity(q.pid));print(q.pid)
    else:
        try:run()
        except BaseException:atomic(OUT/'queue.json',dict(stage='failed',error=traceback.format_exc()));event(stage='failed',error=traceback.format_exc());raise
