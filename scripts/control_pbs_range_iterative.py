"""Scoped pause/recovery for the 23 November iterative-range experiment."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT/'artifacts/pbs_sog_learning_lab_20261121'
OUT = LAB/'range_iterative_20261123'
sys.path.insert(0, str(ROOT))
from scripts.control_pbs_leaf_study import identity, same, atomic, utc


def resume():
    r = json.loads((OUT/'ownership.json').read_text())
    if r.get('resumed'): return
    if same(r['learner']): os.kill(r['learner']['pid'], signal.SIGCONT)
    atomic(LAB/'dashboard_active.json', r['dashboard'])
    r.update(resumed=True, resumed_utc=utc()); atomic(OUT/'ownership.json', r)
    print(json.dumps(r), flush=True)


def pause(pid, minutes):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT/'ownership.json'
    if path.exists():
        old = json.loads(path.read_text())
        if not old.get('resumed'):
            assert same(old['learner']); print(json.dumps(old)); return
    learner = identity(pid)
    assert 'scripts/run_pbs_sog_matrix_cycles.py' in learner['command']
    assert learner['state'] not in ('T', 't', 'Z')
    r = dict(learner=learner, dashboard=json.loads((LAB/'dashboard_active.json').read_text()),
             utc=utc(), deadline=time.time()+60*minutes, resumed=False)
    atomic(path, r)
    os.kill(pid, signal.SIGSTOP)
    with (OUT/'watchdog.log').open('a') as f:
        guard = subprocess.Popen([sys.executable, __file__, 'guard'], stdin=subprocess.DEVNULL,
                                 stdout=f, stderr=f, start_new_session=True)
    r['watchdog_pid'] = guard.pid; atomic(path, r)
    atomic(LAB/'dashboard_active.json', dict(run='matrix_cycles_richer_20261122', phase='studies', study=OUT.name,
        pause_kind='in_memory', last_study='range_leaf_20261123',
        study_description='Iterative independent-range continuation solves: validation, timing, then own-D1 evaluation.'))
    print(json.dumps(r), flush=True)


def guard():
    while True:
        r = json.loads((OUT/'ownership.json').read_text())
        if r.get('resumed'): return
        job = json.loads((OUT/'job.json').read_text()) if (OUT/'job.json').exists() else None
        lost = bool(job and job.get('kind')=='coordinator' and not same(job['identity']))
        if time.time() >= r['deadline'] or lost:
            if job and same(job['identity']):
                os.killpg(job['identity']['pid'], signal.SIGTERM)
                time.sleep(4)
                if same(job['identity']): os.killpg(job['identity']['pid'], signal.SIGKILL)
            resume(); return
        time.sleep(5)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['pause', 'resume', 'guard', 'dashboard'])
    p.add_argument('--learner', type=int, default=277538); p.add_argument('--minutes', type=float, default=60)
    a = p.parse_args()
    if a.mode == 'pause': pause(a.learner, a.minutes)
    elif a.mode == 'resume': resume()
    elif a.mode == 'dashboard':
        active=json.loads((LAB/'dashboard_active.json').read_text())
        assert active.get('study')==OUT.name
        active['phase']='studies';atomic(LAB/'dashboard_active.json',active)
    else: guard()
