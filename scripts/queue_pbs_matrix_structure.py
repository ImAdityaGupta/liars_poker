"""Finite, editable diagnostic queue with retained scores and a study deadline."""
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
from scripts.study_pbs_matrix_structure import OUT,LAB,atomic,event
from scripts.control_pbs_leaf_study import identity,same


def init():
    OUT.mkdir(exist_ok=True)
    targets=[]
    for pid,part in [(282565,'control_pbs_range_iterative.py'),(283681,'queue_pbs_range_iterative.py'),
                     (283780,'run_pbs_range_leaf_study.py'),(277538,'run_pbs_sog_matrix_cycles.py')]:
        v=identity(pid);assert part in ' '.join(v['command']) and v['state'] in ('T','t')
        targets.append(v)
    atomic(OUT/'ownership.json',dict(utc=time.time(),paused=targets,
        old_dashboard=json.loads((LAB/'dashboard_active.json').read_text()),
        reason='User requested stopping range scoring for a two-hour matched mechanism study.'))
    atomic(LAB/'dashboard_active.json',dict(run='matrix_cycles_richer_20261122',phase='studies',
        study=OUT.name,last_study='opening_idea_study_20261122',pause_kind='in_memory',
        study_description='Matched tests: same learned M; mandatory continuation, greedy choice, correctly averaged choice, explicit CFR; plus simple continuation controls.'))
    if not (OUT/'jobs.json').exists():
        jobs=[dict(name='validation',mode='gate')]
        for rule in ('explicit','mandatory','greedy_average','greedy_requery'):
            jobs.append(dict(name=rule,mode='score',rule=rule,games=32))
        jobs.append(dict(name='zero_explicit',mode='score',rule='explicit',payoff='zero',games=32))
        atomic(OUT/'jobs.json',jobs)


def main(a):
    import fcntl
    lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    done=set(json.loads((OUT/'completed_jobs.json').read_text())) if (OUT/'completed_jobs.json').exists() else set()
    deadline=time.time()+a.minutes*60
    child=None
    try:
        while time.time()<deadline:
            jobs=json.loads((OUT/'jobs.json').read_text())
            pending=[j for j in jobs if json.dumps(j,sort_keys=True) not in done]
            if not pending:
                atomic(OUT/'queue.json',dict(stage='complete',pid=os.getpid(),utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),completed=len(done)))
                return
            job=pending[0]
            cmd=[sys.executable,'-u','scripts/study_pbs_matrix_structure.py',job['mode'],'--name',job['name']]
            for key in ('rule','payoff','games','extra','opening','later','seed','source'):
                if key in job:cmd.extend(['--'+key,str(job[key])])
            with (OUT/(job['name']+'.log')).open('a') as f:
                child=subprocess.Popen(cmd,stdout=f,stderr=f,stdin=subprocess.DEVNULL,cwd=ROOT,start_new_session=True)
            atomic(OUT/'queue.json',dict(stage='running',pid=os.getpid(),candidate=job['name'],
                target_per_seat=job.get('games'),child=child.pid,command=cmd,deadline=deadline,
                utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
            while child.poll() is None:
                if time.time()>deadline or (OUT/'STOP').exists():
                    child.terminate()
                    try:child.wait(timeout=15)
                    except subprocess.TimeoutExpired:child.kill();child.wait()
                    event(stage='paused',candidate=job['name'],reason='Study deadline or explicit stop; saved scores and opening retained')
                    atomic(OUT/'queue.json',dict(stage='paused',pid=os.getpid(),candidate=job['name'],
                        reason='Study deadline or explicit stop; saved progress retained',
                        utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
                    return
                time.sleep(3)
            if child.returncode:raise RuntimeError(f'{job["name"]} exited {child.returncode}; see its log')
            child=None;done.add(json.dumps(job,sort_keys=True));atomic(OUT/'completed_jobs.json',sorted(done))
    except Exception:
        event(stage='failed',error=traceback.format_exc())
        atomic(OUT/'queue.json',dict(stage='failed',pid=os.getpid(),error=traceback.format_exc()))
        raise
    finally:
        if child and child.poll() is None:child.terminate()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--init',action='store_true');p.add_argument('--launch',action='store_true')
    p.add_argument('--minutes',type=float,default=100);a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if a.init:init()
    if a.launch:
        with (OUT/'supervisor.log').open('a') as f:
            q=subprocess.Popen([sys.executable,'-u',__file__,'--minutes',str(a.minutes)],cwd=ROOT,
                stdout=f,stderr=f,stdin=subprocess.DEVNULL,start_new_session=True)
        print(json.dumps(dict(pid=q.pid)))
    elif not a.init:main(a)
