"""Temporarily suspend the precision queue, preserving every process in memory.

Only the explicitly identified precision owner, its watchdog and its scorer
are paused. The already paused learner is never resumed by this helper.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / 'artifacts/pbs_sog_learning_lab_20261121'
OUT = LAB / 'last_claim_leaf_20261123'
PRECISION = LAB / 'opening_idea_study_20261122'


def utc(): return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2)); temp.replace(path)


def identity(pid):
    p = Path('/proc') / str(pid)
    f = (p/'stat').read_text().rsplit(')', 1)[1].split()
    return dict(pid=int(pid), start=f[19], state=f[0],
                command=(p/'cmdline').read_bytes().decode().split('\0')[:-1])


def same(saved):
    try:
        q = identity(saved['pid'])
        return q['start'] == saved['start'] and q['command'] == saved['command'] and q['state'] != 'Z'
    except OSError:
        return False


def resume():
    receipt = json.loads((OUT/'pause.json').read_text())
    if receipt.get('resumed'): return
    # The scorer and owner resume before their original watchdog.
    for row in reversed(receipt['paused']):
        if same(row): os.kill(row['pid'], signal.SIGCONT)
    atomic(LAB/'dashboard_active.json', receipt['dashboard'])
    receipt.update(resumed=True, resumed_utc=utc())
    atomic(OUT/'pause.json', receipt)
    print(json.dumps(receipt), flush=True)


def pause(minutes):
    if (OUT/'pause.json').exists():
        old = json.loads((OUT/'pause.json').read_text())
        if not old.get('resumed'):
            assert all(same(v) for v in old['paused'])
            print(json.dumps(old)); return
    receipt = json.loads((PRECISION/'precision_queue.json').read_text())
    owner = identity(receipt['pid'])
    assert 'queue_pbs_opening_precision.py' in ' '.join(owner['command'])
    guards = []
    for p in Path('/proc').iterdir():
        if not p.name.isdigit(): continue
        try: v = identity(int(p.name))
        except OSError: continue
        cmd = v['command']
        if '--watchdog' in cmd and 'queue_pbs_opening_precision.py' in ' '.join(cmd):
            guarded = json.loads(cmd[cmd.index('--watchdog')+1])
            if guarded['pid'] == owner['pid']: guards.append(v)
    assert len(guards) == 1, guards
    original = json.loads((LAB/'dashboard_active.json').read_text())
    paused = []
    try:
        for v in guards + [owner]:
            assert same(v); os.kill(v['pid'], signal.SIGSTOP); paused.append(v)
        # The coordinator cannot replace its child after its stop is observed.
        for _ in range(100):
            if identity(owner['pid'])['state'] in ('T', 't'): break
            time.sleep(.01)
        else: raise RuntimeError('Coordinator did not stop')
        receipt = json.loads((PRECISION/'precision_queue.json').read_text())
        child = identity(receipt['child']['pid'])
        assert 'run_pbs_opening_idea_study.py' in ' '.join(child['command'])
        os.kill(child['pid'], signal.SIGSTOP); paused.append(child)
        record = dict(utc=utc(), paused=paused, dashboard=original, precision=receipt,
                      resumed=False, deadline=time.time()+minutes*60)
        atomic(OUT/'pause.json', record)
        guard = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), 'guard'],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, start_new_session=True)
        record['watchdog_pid'] = guard.pid; atomic(OUT/'pause.json', record)
        print(json.dumps(record), flush=True)
    except BaseException:
        for v in reversed(paused):
            if same(v): os.kill(v['pid'], signal.SIGCONT)
        raise


def guard():
    while True:
        record = json.loads((OUT/'pause.json').read_text())
        if record.get('resumed'): return
        job = json.loads((OUT/'job.json').read_text()) if (OUT/'job.json').exists() else None
        expired = time.time() >= record['deadline']
        lost = bool(job and not same(job['identity']))
        if expired or lost:
            if job and same(job['identity']):
                os.killpg(job['identity']['pid'], signal.SIGTERM)
                time.sleep(3)
                if same(job['identity']): os.killpg(job['identity']['pid'], signal.SIGKILL)
            resume(); return
        time.sleep(5)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['pause','resume','guard'])
    p.add_argument('--minutes', type=float, default=90)
    a = p.parse_args()
    if a.mode == 'pause': pause(a.minutes)
    elif a.mode == 'resume': resume()
    else: guard()
