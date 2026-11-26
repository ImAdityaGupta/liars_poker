"""Transfer GPU ownership from old precision queue to a bounded range study.

The learner remains in memory. Raw scoring is retired; existing score lines
and openings are untouched. Recovery launches projected-only precision.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from queue_pbs_opening_precision import identity, same, atomic, read, utc, ROOT, LAB

OUT = LAB/'range_leaf_20261123'
OLD = LAB/'opening_idea_study_20261122'


def finish():
    rec = read(OUT/'ownership.json')
    if rec.get('restored'): return
    worker = rec['worker']
    assert same(worker), 'Original learner no longer exists; require review'
    atomic(OLD/'queue.json', dict(stage='superseded', utc=utc(), reason='Range study finished; projected precision replaces raw control'))
    cmd = [sys.executable, '-u', str(ROOT/'scripts/queue_pbs_opening_precision.py'),
           '--worker', str(worker['pid']), '--projected-only', '--adopt-paused', '--launch']
    result = subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True)
    rec.update(restored=True, restored_utc=utc(), launch=result.stdout)
    atomic(OUT/'ownership.json', rec)
    print(result.stdout, flush=True)


def pause(minutes):
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT/'ownership.json').exists():
        rec = read(OUT/'ownership.json')
        if not rec.get('restored'):
            assert same(rec['worker']); print(json.dumps(rec)); return
    receipt = read(OLD/'precision_queue.json'); owner = identity(receipt['pid'])
    worker = read(OLD/'precision_pause.json')['worker']
    assert same(worker) and identity(worker['pid'])['state'] in ('T', 't')
    assert 'queue_pbs_opening_precision.py' in ' '.join(owner['command'])
    guards = []
    for p in Path('/proc').iterdir():
        if not p.name.isdigit(): continue
        try: row = identity(int(p.name))
        except OSError: continue
        cmd = row['command']
        if '--watchdog' in cmd and 'queue_pbs_opening_precision.py' in ' '.join(cmd):
            if json.loads(cmd[cmd.index('--watchdog')+1])['pid'] == owner['pid']: guards.append(row)
    assert len(guards) == 1
    # Freeze the owner before reading its child, preventing a launch race.
    for row in guards + [owner]: os.kill(row['pid'], signal.SIGSTOP)
    for _ in range(100):
        if identity(owner['pid'])['state'] in ('T','t'): break
        time.sleep(.01)
    else: raise RuntimeError('Owner did not stop')
    receipt = read(OLD/'precision_queue.json'); child = identity(receipt['child']['pid'])
    assert 'run_pbs_opening_idea_study.py' in ' '.join(child['command'])
    os.kill(child['pid'], signal.SIGSTOP)
    record = dict(utc=utc(), worker=worker, retired=guards+[owner,child],
                  precision=receipt, restored=False, deadline=time.time()+minutes*60)
    atomic(OUT/'ownership.json', record)
    # SIGKILL on already stopped, precisely identified workers avoids their
    # finally/watchdog resuming learning during the ownership transfer.
    for row in [child, owner]+guards:
        if same(row): os.kill(row['pid'], signal.SIGKILL)
    atomic(OLD/'queue.json', dict(stage='superseded', utc=utc(), reason='User prioritizes range-aware continuation; raw score prefix retained'))
    atomic(OUT/'status.json', dict(stage='implementation_and_validation', utc=utc(), reason='GPU reserved for pooled range-conditioned continuation'))
    atomic(LAB/'dashboard_active.json', dict(run='matrix_cycles_richer_20261122', phase='studies',
        study=OUT.name, pause_kind='in_memory', study_description='Range-conditioned compact continuation: validate, tune, then score actual own-D1. Raw control stopped; all prior results retained.'))
    with (OUT/'recovery.log').open('a') as f:
        guard = subprocess.Popen([sys.executable, __file__, 'guard'], cwd=ROOT,
            stdin=subprocess.DEVNULL, stdout=f, stderr=f, start_new_session=True)
    record['recovery_pid'] = guard.pid; atomic(OUT/'ownership.json', record)
    print(json.dumps(record), flush=True)


def guard():
    while True:
        rec = read(OUT/'ownership.json')
        if rec.get('restored'): return
        job = read(OUT/'job.json') if (OUT/'job.json').exists() else None
        lost = bool(job and job.get('kind') == 'coordinator' and not same(job['identity']))
        if time.time() >= rec['deadline'] or lost:
            # A coordinator owns a separate child process group. Retire its
            # exact recorded child before returning the GPU to precision.
            q = read(OUT/'overnight_queue.json') if (OUT/'overnight_queue.json').exists() else {}
            child=q.get('child')
            if child and same(child):
                os.killpg(child['pid'],signal.SIGTERM);time.sleep(3)
                if same(child):os.killpg(child['pid'],signal.SIGKILL)
            if job and same(job['identity']):
                os.killpg(job['identity']['pid'], signal.SIGTERM)
                time.sleep(3)
                if same(job['identity']): os.killpg(job['identity']['pid'], signal.SIGKILL)
            finish(); return
        time.sleep(5)


def replace_guard():
    rec=read(OUT/'ownership.json');old=identity(rec['recovery_pid'])
    assert any('control_pbs_range_study.py' in s for s in old['command']) and 'guard' in old['command']
    with (OUT/'recovery.log').open('a') as f:
        proc=subprocess.Popen([sys.executable,__file__,'guard'],cwd=ROOT,stdin=subprocess.DEVNULL,
            stdout=f,stderr=f,start_new_session=True)
    rec['recovery_pid']=proc.pid;atomic(OUT/'ownership.json',rec)
    if same(old):os.kill(old['pid'],signal.SIGTERM)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['pause','finish','guard','replace-guard'])
    p.add_argument('--minutes', type=float, default=150)
    a = p.parse_args()
    if a.mode == 'pause': pause(a.minutes)
    elif a.mode == 'finish': finish()
    elif a.mode == 'replace-guard': replace_guard()
    else: guard()
