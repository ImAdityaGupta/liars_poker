"""Detached owner for real-size gates and the indefinite five-policy panel."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.control_pbs_leaf_study import atomic,identity,same,utc
LAB=ROOT/'artifacts/pbs_sog_learning_lab_20261121'
OUT=LAB/'five_search_20261124'


def run(a):
    lock=(OUT/'supervisor.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    handoff=json.loads((OUT/'handoff.json').read_text())
    assert handoff['stage']=='learner_checkpointed'
    assert not same(handoff['learner']), 'Learner still owns the GPU'
    active=json.loads((LAB/'dashboard_active.json').read_text())
    active.update(phase='studies',study=OUT.name,pause_kind='checkpoint',
                  study_description='Five frozen-M committed search candidates: validation and size checks.')
    atomic(LAB/'dashboard_active.json',active)
    jobs=[]
    code_hashes={n:hashlib.sha256((ROOT/'scripts'/n).read_bytes()).hexdigest() for n in
          ('pbs_sog_committed.py','run_pbs_five_search.py')}
    code_hashes['tests']=hashlib.sha256((ROOT/'tests/test_pbs_five_search.py').read_bytes()).hexdigest()
    old=json.loads((OUT/'validation.json').read_text()) if (OUT/'validation.json').exists() else {}
    if old.get('code')!=code_hashes or not old.get('passed'):
        jobs.append(('validation',[sys.executable,'-m','pytest','tests/test_pbs_five_search.py','-q','-p','no:cacheprovider']))
    if not all((OUT/f'stress_{name}.json').exists() for name in
               ('c1_commit256k','c2_uniform4','c3_later64k','c4_uniform4_plus1m','c5_grow16')):
        jobs.append(('real_size_smokes',[sys.executable,'-u','scripts/run_pbs_five_search.py','--mode','stress']))
    if not a.smoke_only:
        jobs.append(('indefinite_evaluation',[sys.executable,'-u','scripts/run_pbs_five_search.py']))
    for name,cmd in jobs:
        atomic(OUT/'queue.json',dict(stage='starting',job=name,utc=utc(),pid=os.getpid()))
        atomic(OUT/'status.json',dict(stage=name,utc=utc()))
        with (OUT/(name+'.log')).open('a') as log:
            child=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
            time.sleep(.05)
            atomic(OUT/'supervisor.json',dict(stage='running',job=name,utc=utc(),pid=os.getpid(),child=identity(child.pid)))
            exit_code=child.wait()
        if exit_code:raise RuntimeError(f'{name} failed with exit {exit_code}; retained logs and progress')
        if name=='validation':atomic(OUT/'validation.json',dict(passed=True,utc=utc(),command=cmd,code=code_hashes))
    atomic(OUT/'supervisor.json',dict(stage='smokes_complete' if a.smoke_only else 'complete',utc=utc(),pid=os.getpid()))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--smoke-only',action='store_true')
    a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if a.launch:
        cmd=[sys.executable,__file__]+(['--smoke-only'] if a.smoke_only else [])
        with (OUT/'supervisor.log').open('a') as f:
            child=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
        time.sleep(.5);assert child.poll() is None
        print(json.dumps(identity(child.pid)))
    else:
        try:run(a)
        except BaseException:
            atomic(OUT/'supervisor.json',dict(stage='failed',utc=utc(),error=traceback.format_exc()))
            atomic(OUT/'queue.json',dict(stage='failed',utc=utc(),error=traceback.format_exc()))
            raise
