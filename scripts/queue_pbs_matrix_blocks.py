"""Finite block experiment, followed by the preserved learner's normal resume."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));os.chdir(ROOT)
from scripts.control_pbs_leaf_study import atomic,identity,same,utc
LAB=ROOT/'artifacts/pbs_sog_learning_lab_20261121'
OUT=LAB/'matrix_blocks_20261123'


def resume(owner):
    marker=Path(owner['marker'])
    if marker.exists():
        assert marker.read_text().startswith('Owned by matrix_blocks_20261123;')
        marker.unlink()  # Remove this task's scheduling marker only.
    if same(owner['learner']) and identity(owner['learner']['pid'])['state'] in ('T','t'):
        os.kill(owner['learner']['pid'],signal.SIGCONT)
    if not same(owner['learner']):
        # No duplicate learner, including one resumed by an external operator.
        for p in Path('/proc').iterdir():
            if not p.name.isdigit():continue
            try:r=identity(int(p.name))
            except OSError:continue
            if 'scripts/run_pbs_sog_matrix_cycles.py' in r['command'] and r['state']!='Z':
                raise RuntimeError('Another learner exists; inspect before resuming')
        with (LAB/owner['tag']/'resume_after_matrix_blocks.log').open('a') as log:
            p=subprocess.Popen(owner['learner']['command'],cwd=ROOT,stdin=subprocess.DEVNULL,
                stdout=log,stderr=log,start_new_session=True)
        time.sleep(3)
        if p.poll() is not None:raise RuntimeError('Original learner resume failed; inspect resume log')
        owner['resumed_worker']=identity(p.pid)
    owner.update(resumed=True,resumed_utc=utc());atomic(OUT/'ownership.json',owner)
    active=owner['dashboard'];active['last_study']='matrix_blocks_20261123'
    atomic(LAB/'dashboard_active.json',active)


def main(preserve_in_memory=False):
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    owner=json.loads((OUT/'ownership.json').read_text());assert not owner.get('resumed')
    def state(**kw):atomic(OUT/'queue.json',dict(pid=os.getpid(),utc=utc(),**kw))
    try:
        if preserve_in_memory:
            assert same(owner['learner'])
            assert (LAB/owner['tag']/'checkpoint.pt').stat().st_mtime>owner['checkpoint_mtime']
            assert (OUT/'opening_timing.json').exists(),'Measure memory alongside learner first'
            os.kill(owner['learner']['pid'],signal.SIGSTOP)
            while identity(owner['learner']['pid'])['state'] not in ('T','t'):time.sleep(.05)
        else:
            while same(owner['learner']):
                state(stage='waiting_for_checkpoint',learner=owner['learner']['pid'])
                time.sleep(15)
            oldstatus=json.loads((LAB/owner['tag']/'status.json').read_text())
            assert oldstatus['stage']=='complete',oldstatus
            assert (LAB/owner['tag']/'checkpoint.pt').stat().st_mtime>owner['checkpoint_mtime']
        owner['stage']='in_memory' if preserve_in_memory else 'saved_boundary';atomic(OUT/'ownership.json',owner)
        active=dict(owner['dashboard'],phase='studies',study=OUT.name,pause_kind='in_memory' if preserve_in_memory else 'boundary',
            study_description='Frozen CALL/M leaves in A011-style blocks. New H152 scores are shown in their separate panel.')
        atomic(LAB/'dashboard_active.json',active)
        base=[sys.executable,'-u','scripts/run_pbs_matrix_blocks.py','--chunk','4096']
        jobs=[('integration_smoke',['--mode','score','--updates','64','--games','4']),
              ('H152_comparison',['--mode','score','--updates','4096','--games','256','--batch','64'])]
        if not preserve_in_memory:jobs.insert(0,('full_opening_timing',['--mode','bench','--full','--bench-updates','16']))
        for name,args in jobs:
            with (OUT/(name+'.log')).open('a') as log:
                p=subprocess.Popen(base+args,cwd=ROOT,stdout=log,stderr=log,stdin=subprocess.DEVNULL)
                state(stage='running',job=name,child=identity(p.pid),command=base+args)
                code=p.wait()
            if code:raise RuntimeError(f'{name} exited {code}; progress retained in {name}.log')
        state(stage='complete')
    except BaseException:
        state(stage='failed',error=traceback.format_exc());raise
    finally:
        resume(owner)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--preserve-in-memory',action='store_true');a=p.parse_args()
    if a.launch:
        OUT.mkdir(parents=True,exist_ok=True)
        with (OUT/'supervisor.log').open('a') as log:
            proc=subprocess.Popen([sys.executable,'-u',__file__]+(['--preserve-in-memory'] if a.preserve_in_memory else []),cwd=ROOT,stdin=subprocess.DEVNULL,
                stdout=log,stderr=log,start_new_session=True)
        time.sleep(.3);assert proc.poll() is None
        print(json.dumps(identity(proc.pid)))
    else:main(a.preserve_in_memory)
