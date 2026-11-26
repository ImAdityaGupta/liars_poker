"""Completion-gated finite allocation study; preserve and resume old jobs."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
from scripts.control_pbs_leaf_study import atomic,identity,same,utc
OUT=ROOT/'artifacts/pbs_sog_learning_lab_20261121/deviation_allocation_20261124'
FIVE=OUT.parent/'five_search_20261124'


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def run(a):
    import fcntl
    lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    me=identity(os.getpid())
    def publish(stage,**extra):atomic(OUT/'queue.json',dict(stage=stage,owner=me,utc=utc(),**extra))
    # User explicitly cancelled the remaining attacker evaluation on Nov 24.
    attack=read(FIVE/'continuation_attack'/'queue.json')
    if attack.get('stage') not in ('complete','cancelled_by_user'):
        raise RuntimeError('Prior attacker must be completed or explicitly cancelled before new GPU work')
    if attack.get('owner') and same(attack['owner']):
        raise RuntimeError('Prior attacker owner is still alive')
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():continue
        try:proc=identity(int(path.name))
        except (OSError,ValueError,IndexError):continue
        if proc['state']!='Z' and any(v.endswith('run_pbs_continuation_attack.py') for v in proc['command']):
            raise RuntimeError('Prior attacker worker is still alive')
    receipt=read(OUT/'pause.json')
    if not receipt or receipt.get('resumed'):
        match=read(FIVE/'c4_vs_hybrid152'/'owner.json')
        if not match.get('resumed') and match.get('owner') and same(match['owner']):
            from scripts.control_pbs_c4_attacker import main as control
            control(False)
            receipt=dict(kind='hybrid_match',resumed=False,utc=utc())
        else:
            sup=read(FIVE/'supervisor.json');worker=sup.get('child')
            if not worker or not same(worker):raise RuntimeError('Cannot identify original evaluator to preserve')
            assert any(x.endswith('run_pbs_five_search.py') for x in worker['command'])
            original=identity(worker['pid'])
            os.kill(worker['pid'],signal.SIGSTOP)
            for _ in range(100):
                if identity(worker['pid'])['state'] in ('T','t'):break
                time.sleep(.01)
            else:raise RuntimeError('Original evaluator did not pause')
            receipt=dict(kind='five_search',worker=original,resumed=False,utc=utc())
        atomic(OUT/'pause.json',receipt)
    def child(label,cmd):
        with (OUT/(label+'.log')).open('a') as f:
            p=subprocess.Popen(cmd,stdout=f,stderr=f,stdin=subprocess.DEVNULL)
            time.sleep(.05)
            publish('running',job=label,child=identity(p.pid))
            code=p.wait()
        if code:raise RuntimeError(f'{label} failed with exit {code}; saved progress retained')
    try:
        child('validation',[sys.executable,'-m','pytest','tests/test_pbs_deviation_allocation.py',
                            'tests/test_pbs_five_search.py','-q','-p','no:cacheprovider'])
        atomic(OUT/'validation.json',dict(passed=True,utc=utc()))
        child('full_size_smokes',[sys.executable,'-u','scripts/run_pbs_deviation_allocation.py','--mode','smoke'])
        child('build_and_evaluate',[sys.executable,'-u','scripts/run_pbs_deviation_allocation.py','--games',str(a.games)])
    finally:
        # The cancelled C2/C4 attacker is never resumed by this queue.
        # Once our child exits, restore the jobs we suspended, even on failure.
        if receipt['kind']=='hybrid_match':
            from scripts.control_pbs_c4_attacker import main as control
            control(True)
        elif same(receipt['worker']):os.kill(receipt['worker']['pid'],signal.SIGCONT)
        receipt.update(resumed=True,resumed_utc=utc());atomic(OUT/'pause.json',receipt)
    publish('complete',resumed_prior_evaluations=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--games',type=int,default=192)
    a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if a.launch:
        previous=read(OUT/'queue.json')
        if previous.get('owner') and same(previous['owner']):raise RuntimeError('Allocation owner already exists')
        with (OUT/'owner.log').open('a') as f:
            proc=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--games',str(a.games)],
                stdout=f,stderr=f,stdin=subprocess.DEVNULL,start_new_session=True)
        time.sleep(.5);assert proc.poll() is None
        print(json.dumps(identity(proc.pid)))
    else:
        try:run(a)
        except Exception:
            atomic(OUT/'queue.json',dict(stage='failed',owner=identity(os.getpid()),utc=utc(),error=traceback.format_exc()))
            raise
