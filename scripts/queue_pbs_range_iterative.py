"""Finite iterative-range own-D1 study with saved scores and learner recovery."""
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
from scripts import control_pbs_range_iterative as control
OUT=control.OUT


def log(**row):
    row.update(utc=control.utc(),pid=os.getpid());control.atomic(OUT/'queue.json',row)
    with (OUT/'queue_events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)


def main(a):
    import fcntl
    lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    receipt=json.loads((OUT/'ownership.json').read_text())
    assert not receipt.get('resumed') and control.same(receipt['learner'])
    assert control.identity(receipt['learner']['pid'])['state'] in ('T','t')
    receipt['deadline']=time.time()+a.hours*3600;control.atomic(OUT/'ownership.json',receipt)
    control.atomic(control.LAB/'dashboard_active.json',dict(run='matrix_cycles_richer_20261122',phase='studies',
        study=OUT.name,pause_kind='in_memory',last_study='range_leaf_20261123',
        study_description='128 refreshed-belief inner updates per independent PBS; then own-D1, 128 trajectories/seat. Original learner resumes afterwards.'))
    owner=control.identity(os.getpid());control.atomic(OUT/'job.json',dict(kind='coordinator',identity=owner,utc=control.utc()))
    child=None
    def run(command,label,timeout):
        nonlocal child
        with (OUT/f'{label}.log').open('a') as f:
            child=subprocess.Popen(command,cwd=ROOT,stdout=f,stderr=f,stdin=subprocess.DEVNULL)
            log(stage='running',task=label,child=child.pid,command=command,requested_per_seat=a.games)
            try:code=child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                child.terminate();child.wait(timeout=15);raise
            child=None
        if code:raise RuntimeError(f'{label} exited {code}; progress retained')
    try:
        if not (OUT/'workspace_validation.json').exists():
            run([sys.executable,'-u','scripts/validate_pbs_range_workspace.py'],'validation',600)
        command=[sys.executable,'-u','scripts/run_pbs_range_leaf_study.py','--solver','iterative',
            '--study',OUT.name,'--name','range_iter128_4k','--inner-updates','128','--batch','4','--games',str(a.games),
            '--report','docs/experiments/showdown_rank6/2026-11-23_14-00-00_iterative_range_continuations.md']
        run(command,'production',int((a.hours-.2)*3600))
        result=json.loads((OUT/'range_iter128_4k/result.json').read_text())
        assert all(result['scores'][seat]['n']>=a.games for seat in ('P1','P2'))
        log(stage='complete',result=result)
    except Exception:
        log(stage='failed',error=traceback.format_exc());raise
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:child.wait(timeout=15)
            except subprocess.TimeoutExpired:child.kill();child.wait()
        control.resume()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');p.add_argument('--games',type=int,default=128)
    p.add_argument('--hours',type=float,default=6);a=p.parse_args();OUT.mkdir(parents=True,exist_ok=True)
    if a.launch:
        with (OUT/'supervisor.log').open('a') as f:
            child=subprocess.Popen([sys.executable,'-u',__file__,*[v for v in sys.argv[1:] if v!='--launch']],
                cwd=ROOT,stdout=f,stderr=f,stdin=subprocess.DEVNULL,start_new_session=True)
        print(json.dumps(dict(pid=child.pid)))
    else:main(a)
