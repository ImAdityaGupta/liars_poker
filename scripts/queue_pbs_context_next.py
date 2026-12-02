"""Finite data-quality ablations after the current local-decision screen."""
import argparse
import os
import subprocess
import sys
import time
import traceback
from scripts.run_pbs_context_research import ROOT,OUT,atomic,event,read
from scripts.control_pbs_leaf_study import identity,same


def run():
    owner=read(OUT/'followup_launch.json')
    while owner and same(owner):time.sleep(5)
    assert read(OUT/'queue.json').get('stage')=='complete','Previous diagnostics did not finish'
    tasks=[('data_audit_before',['-m','scripts.audit_pbs_context_data']),
        ('independent_data_fit',['-m','scripts.run_pbs_context_research','fit','--steps','4000','--tag','independent',
            '--independent-only','--arms','dense_aux','row2_aux','potential_aux']),
        ('data_audit_after',['-m','scripts.audit_pbs_context_data'])]
    for name,args in tasks:
        atomic(OUT/'queue.json',dict(stage=name,note='Small independent-target/data-feasibility tests; no long builds.'))
        with (OUT/f'{name}.log').open('a') as log:
            q=subprocess.Popen([sys.executable,'-u',*args],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
        atomic(OUT/'next_worker.json',dict(identity(q.pid),task=name))
        if q.wait():raise RuntimeError(f'{name} failed; saved work retained')
    atomic(OUT/'queue.json',dict(stage='complete',note='Independent-target ablation completed; review before promotion.'))
    event(stage='data_followup_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        old=read(OUT/'next_launch.json');assert not (old and same(old))
        with (OUT/'next.log').open('a') as log:
            q=subprocess.Popen([sys.executable,'-u','-m','scripts.queue_pbs_context_next'],cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True,
                env=dict(os.environ,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'))
        atomic(OUT/'next_launch.json',identity(q.pid));print(q.pid)
    else:
        try:run()
        except BaseException:atomic(OUT/'queue.json',dict(stage='failed',error=traceback.format_exc()));event(stage='failed',error=traceback.format_exc());raise
