"""Finite capacity/data scaling study, serialized on the research GPU."""
import argparse
import os
import subprocess
import sys
import time
import traceback
from scripts.run_pbs_context_research import ROOT,OUT,atomic,event,read
from scripts.control_pbs_leaf_study import identity,same


def run(resume=False):
    owner=read(OUT/'next_launch.json')
    while owner and same(owner):time.sleep(5)
    assert resume or read(OUT/'queue.json').get('stage')=='complete','Previous study did not complete'
    tasks=[('capacity_probe',['-m','scripts.probe_pbs_context_capacity']),
        ('small_lr_fit',['-m','scripts.run_pbs_context_research','fit','--steps','4000','--tag','small_lr',
            '--lr','.0003','--independent-only','--arms','dense_aux','row2_aux','potential_aux']),
        ('broader_data',['-m','scripts.collect_pbs_context_scale','--anchors','256','--batch','24','--updates','512']),
        ('broader_fit',['-m','scripts.run_pbs_context_research','fit','--steps','4000','--tag','broader',
            '--lr','.0003','--independent-only','--extra-data',str(OUT/'broader_data/rows.pt'),
            '--arms','dense_aux','row2_aux','potential_aux']),
        ('anchored_fit',['-m','scripts.run_pbs_context_research','fit','--steps','4000','--tag','anchored',
            '--lr','.0003','--independent-only','--extra-data',str(OUT/'broader_data/rows.pt'),
            '--anchor-original','--arms','dense_aux','row2_aux'])]
    for name,args in tasks:
        if resume and name=='capacity_probe' and (OUT/'capacity_oracle.json').exists():continue
        if resume and name=='broader_data' and (OUT/'broader_data/rows.pt').exists():continue
        atomic(OUT/'queue.json',dict(stage=name,note='Finite capacity / matched smaller-learning-rate / broader-data study. No old queue resumes.'))
        with (OUT/f'{name}.log').open('a') as log:
            q=subprocess.Popen([sys.executable,'-u',*args],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
        atomic(OUT/'scale_worker.json',dict(identity(q.pid),task=name))
        if q.wait():raise RuntimeError(f'{name} failed; saved progress retained')
    atomic(OUT/'queue.json',dict(stage='complete',note='Capacity and data scaling study complete; review before policy promotion.'))
    event(stage='scale_study_complete')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.launch:
        old=read(OUT/'scale_launch.json');assert not(old and same(old))
        with (OUT/'scale.log').open('a') as log:
            q=subprocess.Popen([sys.executable,'-u','-m','scripts.queue_pbs_context_scale']+(['--resume'] if a.resume else []),cwd=ROOT,
                stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True,
                env=dict(os.environ,PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'))
        atomic(OUT/'scale_launch.json',identity(q.pid));print(q.pid)
    else:
        try:run(a.resume)
        except BaseException:atomic(OUT/'queue.json',dict(stage='failed',error=traceback.format_exc()));event(stage='failed',error=traceback.format_exc());raise
