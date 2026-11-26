"""Finish the finite mechanism study and restore its preserved learner.

The user stopped the old range-scoring study. Retire its suspended processes
without restarting its expired watchdog. All saved artifacts remain intact.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.control_pbs_leaf_study import atomic,identity,same,utc
LAB=ROOT/'artifacts/pbs_sog_learning_lab_20261121'
OUT=LAB/'matrix_structure_20261123'


def refresh_dashboard():
    old=[]
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():continue
        try:record=identity(int(path.name))
        except OSError:continue
        if any(arg.endswith('/monitor_pbs_sog_matrix.py') for arg in record['command']):
            old.append(record)
    for record in old:
        if same(record):os.kill(record['pid'],signal.SIGTERM)
    limit=time.monotonic()+5
    while any(same(record) for record in old) and time.monotonic()<limit:time.sleep(.1)
    assert not any(same(record) for record in old),'Dashboard did not stop; no duplicate launched'
    with (OUT/'dashboard.log').open('a') as log:
        child=subprocess.Popen([sys.executable,'-u','scripts/monitor_pbs_sog_matrix.py','--port','18813'],
            cwd=ROOT,stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
    atomic(OUT/'dashboard.json',dict(pid=child.pid,utc=utc()))
    print(json.dumps(dict(dashboard_pid=child.pid)))


def finish():
    receipt=json.loads((OUT/'ownership.json').read_text())
    if (OUT/'handoff.json').exists():
        print((OUT/'handoff.json').read_text());return
    queue=json.loads((OUT/'queue.json').read_text())
    assert queue.get('stage')=='complete','Finite diagnostics are not complete; do not restore learning yet'
    completed=set(json.loads((OUT/'completed_jobs.json').read_text()))
    jobs=json.loads((OUT/'jobs.json').read_text())
    assert all(json.dumps(job,sort_keys=True) in completed for job in jobs),'Pending diagnostic jobs remain'
    for field in ('pid','child'):
        pid=queue.get(field)
        if not pid:continue
        try:live=identity(pid)
        except OSError:continue
        assert live['state']=='Z' or not any('matrix_structure' in arg for arg in live['command']),(
            'Diagnostic process still active; finish it before restoring learning',live)
    learners=[r for r in receipt['paused'] if 'scripts/run_pbs_sog_matrix_cycles.py' in r['command']]
    assert len(learners)==1
    learner=learners[0]
    assert same(learner) and identity(learner['pid'])['state'] in ('T','t')
    old=[r for r in receipt['paused'] if r['pid']!=learner['pid']]
    for record in old:
        if not same(record):continue
        assert identity(record['pid'])['state'] in ('T','t'),record
        os.kill(record['pid'],signal.SIGTERM)
        os.kill(record['pid'],signal.SIGCONT)
    limit=time.monotonic()+10
    while any(same(record) for record in old) and time.monotonic()<limit:time.sleep(.1)
    for record in old:
        if same(record):os.kill(record['pid'],signal.SIGKILL)
    time.sleep(.2)
    assert not any(same(record) for record in old),'Old range processes still active'
    owner_path=LAB/'range_iterative_20261123/ownership.json'
    owner=json.loads(owner_path.read_text())
    owner.update(resumed=True,resumed_utc=utc(),retired_by=OUT.name,
        reason='Range scoring stopped at user request; saved opening and scores retained. Learner restored after mechanism study.')
    atomic(owner_path,owner)
    atomic(LAB/'range_iterative_20261123/queue.json',dict(stage='paused',utc=utc(),
        reason='Stopped at user request; superseded by CALL/M mechanism diagnostics; artifacts retained.'))
    os.kill(learner['pid'],signal.SIGCONT)
    time.sleep(.2)
    assert same(learner) and identity(learner['pid'])['state'] not in ('T','t','Z')
    atomic(LAB/'dashboard_active.json',dict(run='matrix_cycles_richer_20261122',phase='learning',
        last_study=OUT.name,study=OUT.name,study_description='Completed finite CALL/M mechanism diagnostics; original learner resumed unchanged.'))
    result=dict(utc=utc(),learner=identity(learner['pid']),retired_range_processes=old,
        recipe_changed=False,artifacts_deleted=False)
    atomic(OUT/'handoff.json',result)
    print(json.dumps(result))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume-learning',action='store_true')
    parser.add_argument('--refresh-dashboard',action='store_true')
    args=parser.parse_args()
    if args.resume_learning:finish()
    if args.refresh_dashboard:refresh_dashboard()
