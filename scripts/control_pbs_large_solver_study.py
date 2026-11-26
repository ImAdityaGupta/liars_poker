"""Pause score queues and release their CUDA contexts; preserve every saved result."""
import json
import os
from pathlib import Path
import signal
import time
from scripts.control_pbs_leaf_study import atomic, identity, same, utc

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT/'artifacts/pbs_sog_learning_lab_20261121'
OUT = LAB/'large_solver_20261125'

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT/'pause.json').exists():
        print((OUT/'pause.json').read_text()); return
    source = LAB/'minraise_d1_20261125'
    owner = json.loads((source/'launch.json').read_text())['process']
    assert same(owner)
    os.kill(owner['pid'], signal.SIGSTOP)
    while identity(owner['pid'])['state'] not in ('T','t'): time.sleep(.01)
    children = Path(f"/proc/{owner['pid']}/task/{owner['pid']}/children").read_text().split()
    workers = [identity(int(p)) for p in children]
    assert all('--worker' in w['command'] and 'scripts.run_pbs_minraise_d1' in w['command'] for w in workers)
    # Older score workers are already stopped, their atomic records and frozen
    # openings persist on disk. Their schedulers remain stopped too.
    for pid, token in [(299034,'run_pbs_five_search'), (303094,'run_pbs_c4_hybrid'),
                       (314396,'queue_pbs_allocation_precision')]:
        try: row = identity(pid)
        except OSError: continue
        assert row['state'] in ('T','t'), row
        assert token in ' '.join(row['command']), row
        workers.append(row)
    record = dict(utc=utc(), owner=owner, workers=workers,
                  dashboard=json.loads((LAB/'dashboard_active.json').read_text()),
                  status=json.loads((source/'status.json').read_text()),
                  resume='Restart scorers from atomic records; do not SIGCONT old schedulers',
                  reason='User requested pausing evaluation for large-tree optimization')
    atomic(OUT/'pause.json', record)
    for row in workers:
        if same(row):
            os.kill(row['pid'], signal.SIGTERM)
            os.kill(row['pid'], signal.SIGCONT)
    for _ in range(100):
        if not any(same(w) for w in workers): break
        time.sleep(.1)
    assert not any(same(w) for w in workers), 'Scorer did not release GPU'
    status = dict(record['status'], stage='paused_for_solver_optimization', utc=utc())
    atomic(source/'status.json', status)
    atomic(OUT/'scores_at_pause.json', json.loads((source/'summary.json').read_text()))
    print(json.dumps(dict(paused_owner=owner['pid'], released_workers=[w['pid'] for w in workers], utc=utc())))

if __name__ == '__main__': main()
