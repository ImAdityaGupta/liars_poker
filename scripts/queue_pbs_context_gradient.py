"""Finite hard-choice fitting-gradient diagnostic after data study completes."""
import argparse
import os
import subprocess
import sys
import time
import traceback
from scripts.run_pbs_context_research import ROOT,OUT,atomic,event,read
from scripts.control_pbs_leaf_study import identity,same

def run():
    owner=read(OUT/'scale_launch.json')
    while owner and same(owner):time.sleep(5)
    assert read(OUT/'queue.json').get('stage')=='complete'
    atomic(OUT/'queue.json',dict(stage='choice_gradient_fit',note='Training-only gradient test; exact CALL/M forward values and deployed policy rules unchanged.'))
    with (OUT/'choice_gradient_fit.log').open('a') as f:
        q=subprocess.Popen([sys.executable,'-u','-m','scripts.run_pbs_context_research','fit','--steps','4000','--tag','choice_gradient',
            '--lr','.0003','--independent-only','--extra-data',str(OUT/'broader_data/rows.pt'),
            '--anchor-original','--choice-temperature','.05','--arms','dense_aux','row2_aux'],cwd=ROOT,
            stdin=subprocess.DEVNULL,stdout=f,stderr=f)
    atomic(OUT/'gradient_worker.json',identity(q.pid));assert q.wait()==0,'Gradient diagnostic failed'
    with (OUT/'dense_capacity.log').open('a') as f:
        q=subprocess.Popen([sys.executable,'-u','-m','scripts.probe_pbs_context_dense_capacity'],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f)
    atomic(OUT/'gradient_worker.json',identity(q.pid));assert q.wait()==0,'Capacity diagnostic failed'
    atomic(OUT/'queue.json',dict(stage='complete',note='All finite fitting diagnostics complete; review before policy promotion.'))
    event(stage='gradient_study_complete')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        old=read(OUT/'gradient_launch.json');assert not(old and same(old))
        with (OUT/'gradient.log').open('a') as f:
            q=subprocess.Popen([sys.executable,'-u','-m','scripts.queue_pbs_context_gradient'],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True,
                env=dict(os.environ,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'))
        atomic(OUT/'gradient_launch.json',identity(q.pid));print(q.pid)
    else:
        try:run()
        except BaseException:atomic(OUT/'queue.json',dict(stage='failed',error=traceback.format_exc()));event(stage='failed',error=traceback.format_exc());raise
