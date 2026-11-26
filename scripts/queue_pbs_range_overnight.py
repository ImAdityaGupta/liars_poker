"""Finite range study -> saved projected-opening precision -> original learner.

Scoring resumes append-only indexed prefixes after one retry. Supervisor and
worker are separate; GPU allocations are released before the next queue starts.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
ROOT=Path(__file__).resolve().parents[1];os.chdir(ROOT);sys.path.insert(0,str(ROOT))
from scripts import control_pbs_range_study as control
OUT=control.OUT


def log(**row):
    row.update(utc=control.utc(),pid=os.getpid())
    control.atomic(OUT/'overnight_queue.json',row)
    control.atomic(OUT/'queue.json',row)
    with (OUT/'overnight_events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps(row),flush=True)


def main():
    import fcntl
    lock=(OUT/'overnight.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rec=control.read(OUT/'ownership.json')
    assert not rec.get('restored') and control.same(rec['worker'])
    assert control.identity(rec['worker']['pid'])['state'] in ('T','t')
    smoke=control.read(OUT/'range_smoke/result.json')
    assert all(smoke['scores'][s]['n']==2 for s in ('P1','P2'))
    # Enough time for retries, while preserving a bounded independent recovery.
    rec['deadline']=time.time()+4*3600;control.atomic(OUT/'ownership.json',rec)
    control.replace_guard()
    owner=control.identity(os.getpid())
    control.atomic(OUT/'job.json',dict(identity=owner,kind='coordinator',utc=control.utc()))
    child=None
    try:
        command=[sys.executable,'-u','scripts/run_pbs_range_leaf_study.py','--games','128']
        for attempt in (1,2):
            with (OUT/'production.log').open('a') as f:
                child=subprocess.Popen(command,cwd=ROOT,stdout=f,stderr=f,stdin=subprocess.DEVNULL,start_new_session=True)
                # The child registers itself; restore the coordinator receipt
                # immediately, and again after exec, to keep recovery ownership.
                ident=control.identity(child.pid);ident['command']=command
                log(stage='running',candidate='range_backward1_4k',target_per_seat=128,
                    attempt=attempt,child=ident,command=command,
                    next='Projected64k/256k to512 per seat, then original indefinite learner')
                last_progress=time.monotonic();last_size=-1;started=time.monotonic()
                while child.poll() is None:
                    control.atomic(OUT/'job.json',dict(identity=owner,kind='coordinator',utc=control.utc()))
                    size=(OUT/'production.log').stat().st_size
                    if size!=last_size:last_progress=time.monotonic();last_size=size
                    if time.monotonic()-last_progress>900 or time.monotonic()-started>90*60:
                        os.killpg(child.pid,signal.SIGTERM)
                        try:child.wait(timeout=10)
                        except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
                        break
                    time.sleep(5)
                code=child.wait();child=None
            if code==0:
                result=control.read(OUT/'range_backward1_4k/result.json')
                assert all(result['scores'][s]['n']>=128 for s in ('P1','P2'))
                log(stage='complete',result=result,next='Projected-opening precision, then saved learner')
                break
            log(stage='retry' if attempt==1 else 'failed',exit_code=code,attempt=attempt,
                reason='Saved opening and per-game prefixes retained')
        else:raise RuntimeError('Range scoring failed twice; returning GPU to established precision queue')
    except Exception:
        log(stage='failed',error=traceback.format_exc());raise
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
        control.finish()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--launch',action='store_true');a=p.parse_args()
    if a.launch:
        with (OUT/'overnight.log').open('a') as f:
            q=subprocess.Popen([sys.executable,'-u',__file__],cwd=ROOT,stdout=f,stderr=f,
                stdin=subprocess.DEVNULL,start_new_session=True)
        print(json.dumps(dict(pid=q.pid)))
    else:main()
