"""Pause the old scoring owner and release its reloadable CUDA worker."""
import json
import os
from pathlib import Path
import signal
import time
from scripts.control_pbs_leaf_study import atomic, identity, same, utc

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / 'artifacts/pbs_sog_learning_lab_20261121'
OLD = LAB / 'large_opening_20261125'
OUT = LAB / 'matrix_refit_20261125'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT/'pause.json').exists():
        print((OUT/'pause.json').read_text())
        return
    owner = identity(json.loads((OLD/'owner.json').read_text())['pid'])
    assert 'scripts.run_pbs_large_overnight' in owner['command']
    assert '--score' not in owner['command']
    os.kill(owner['pid'], signal.SIGSTOP)
    for _ in range(100):
        if identity(owner['pid'])['state'] in ('T', 't'):
            break
        time.sleep(.02)
    else:
        raise RuntimeError('Scoring owner did not pause')
    worker = identity(json.loads((OLD/'worker.json').read_text())['pid'])
    assert 'scripts.run_pbs_large_overnight' in worker['command']
    assert '--score' in worker['command']
    before = json.loads((OLD/'status.json').read_text())
    os.kill(worker['pid'], signal.SIGTERM)
    for _ in range(200):
        if not same(worker):
            break
        time.sleep(.05)
    else:
        raise RuntimeError('Scorer has not released its CUDA context')
    record = dict(utc=utc(), owner=owner, released_worker=worker,
        prior_status=before, completed_records_preserved=True,
        note='Owner remains stopped. Restart its scoring queue deliberately; do not blindly SIGCONT.')
    atomic(OUT/'pause.json', record)
    atomic(OLD/'status.json', dict(stage='paused_for_matrix_refit', utc=utc(),
        output=str(OUT), note='Completed scores and both saved openings retained.'))
    print(json.dumps(record))


if __name__ == '__main__':
    main()
