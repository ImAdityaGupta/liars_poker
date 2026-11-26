"""Finite own-D1 queue; preserve the current learner and resume it in finally."""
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
OUT=LAB/'matrix_block_d1_20261124'


def restore(owner):
    if same(owner['learner']):
        os.kill(owner['learner']['pid'],signal.SIGCONT)
    else:raise RuntimeError('Preserved learner exited; inspect before launching a replacement')
    owner.update(resumed=True,resumed_utc=utc());atomic(OUT/'ownership.json',owner)
    active=dict(owner['dashboard'],last_study=OUT.name);atomic(LAB/'dashboard_active.json',active)


def main(a):
    lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def status(**kw):atomic(OUT/'queue.json',dict(pid=os.getpid(),utc=utc(),**kw))
    found=[]
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():continue
        try:r=identity(int(path.name))
        except OSError:continue
        if 'scripts/run_pbs_sog_matrix_cycles.py' in r['command'] and r['state']!='Z':found.append(r)
    assert len(found)==1,found
    assert found[0]['state'] not in ('T','t'),'Another task already owns the paused learner'
    owner=dict(learner=found[0],dashboard=json.loads((LAB/'dashboard_active.json').read_text()),utc=utc(),resumed=False)
    atomic(OUT/'ownership.json',owner);child=None
    try:
        # The learner's temporary label workspace can be 18 GiB. Wait for a
        # smaller natural stage; do not sacrifice the in-progress replay/data.
        while True:
            assert same(owner['learner']),'Learner changed while awaiting a memory window'
            text=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
            free=int(text.strip().splitlines()[0])
            if free>=16384:
                os.kill(owner['learner']['pid'],signal.SIGSTOP)
                while identity(owner['learner']['pid'])['state'] not in ('T','t'):time.sleep(.05)
                text=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
                if int(text.strip().splitlines()[0])>=16384:break
                os.kill(owner['learner']['pid'],signal.SIGCONT)
            status(stage='waiting_for_memory_window',free_gpu_mib=free,required_gpu_mib=16384,
                learner=owner['learner']['pid'],target_per_seat=a.games)
            atomic(OUT/'status.json',dict(stage='waiting_for_memory_window',utc=utc(),free_gpu_mib=free,
                description='Learner continues until it releases the large label workspace. No progress is discarded.'))
            time.sleep(10)
        # Preserve the previous work exactly; no termination or checkpoint deletion.
        active=dict(owner['dashboard'],phase='studies',study=OUT.name,pause_kind='in_memory',
            study_description='Own-D1 for frozen CALL/M blocks: all current iterates, eight past particles, independent scoring.')
        atomic(LAB/'dashboard_active.json',active)
        jobs=[('correctness',[sys.executable,'-m','pytest','tests/test_pbs_matrix_block_d1.py','-q','-p','no:cacheprovider']),
              ('batch_timing',[sys.executable,'-u','scripts/run_pbs_matrix_block_d1.py','--mode','bench','--updates','64']),
              ('integration_smoke',[sys.executable,'-u','scripts/run_pbs_matrix_block_d1.py','--updates','32','--games','2','--particles','2','--batch','8'])]
        if not a.gates_only:
            jobs.append(('ownD1',[sys.executable,'-u','scripts/run_pbs_matrix_block_d1.py','--games',str(a.games),'--batch','8']))
        for name,cmd in jobs:
            if name=='ownD1':
                # Tests/short probes release their GPU allocations before this stage.
                assert json.loads((OUT/'batch_parity.json').read_text())['passed']
            status(stage='starting',job=name,target_per_seat=a.games)
            with (OUT/(name+'.log')).open('a') as log:
                child=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=log)
                status(stage='running',job=name,child=identity(child.pid),target_per_seat=a.games)
                code=child.wait()
            if code:raise RuntimeError(f'{name} exited {code}; saved progress retained in {name}.log')
            atomic(OUT/(name+'_complete.json'),dict(utc=utc(),command=cmd,passed=True))
        status(stage='complete',target_per_seat=a.games)
    except BaseException:
        if child is not None and child.poll() is None:
            child.terminate()
            try:child.wait(timeout=20)
            except subprocess.TimeoutExpired:child.kill();child.wait()
        status(stage='failed',error=traceback.format_exc());raise
    finally:restore(owner)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--gates-only',action='store_true')
    p.add_argument('--games',type=int,default=128);a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if a.launch:
        with (OUT/'supervisor.log').open('a') as log:
            proc=subprocess.Popen([sys.executable,'-u',__file__,'--games',str(a.games)]+(['--gates-only'] if a.gates_only else []),
                cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        time.sleep(.3);assert proc.poll() is None;print(json.dumps(identity(proc.pid)))
    else:main(a)
