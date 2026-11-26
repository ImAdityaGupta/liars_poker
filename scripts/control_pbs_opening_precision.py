"""Pause refit scoring in memory for the exact-opening precision study."""
import argparse
import json
import os
from pathlib import Path
import signal
import time
from scripts.control_pbs_leaf_study import atomic, identity, same, utc

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT/'artifacts/pbs_sog_learning_lab_20261121'
REFIT = LAB/'matrix_refit_20261125'
OUT = LAB/'opening_precision_20261125'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT/'pause.json'
    if path.exists():
        saved = json.loads(path.read_text())
        assert all(same(p) and identity(p['pid'])['state'] in ('T','t') for p in saved['paused'])
        print(json.dumps(saved));return
    paused = []
    for file, module in [('owner.json', 'scripts.queue_pbs_m_refit_only'),
                         ('worker.json', 'scripts.run_pbs_m_refit')]:
        p = identity(json.loads((REFIT/file).read_text())['pid'])
        assert module in p['command']
        if file == 'worker.json':assert '--score' in p['command'] and 'refit' in p['command']
        os.kill(p['pid'], signal.SIGSTOP)
        for _ in range(200):
            if identity(p['pid'])['state'] in ('T','t'):break
            time.sleep(.01)
        else:raise RuntimeError('Process failed to pause')
        paused.append(p)
    receipt = dict(utc=utc(), paused=paused, resumable_in_memory=True,
        prior_status=json.loads((REFIT/'status.json').read_text()),
        reason='User requested gap CI audit and exact-opening integration investigation')
    atomic(path, receipt)
    atomic(REFIT/'status.json',dict(stage='paused_for_exact_opening_study',utc=utc(),study=str(OUT)))
    print(json.dumps(receipt))


def resume_worker():
    """Resume the saved scorer; leave its owner paused for queue replacement."""
    path = OUT/'pause.json'
    saved = json.loads(path.read_text())
    owner, worker = saved['paused']
    assert same(owner) and identity(owner['pid'])['state'] in ('T', 't')
    assert same(worker) and 'scripts.run_pbs_m_refit' in worker['command']
    assert '--score' in worker['command'] and 'refit' in worker['command']
    os.kill(worker['pid'], signal.SIGCONT)
    saved['worker_resumed_utc'] = utc()
    atomic(path, saved)
    atomic(REFIT/'status.json', dict(stage='evaluation_resumed', arm='refit', utc=utc(),
        note='Same in-flight scorer resumed; precision queue will adopt it.'))
    print(json.dumps(dict(worker=identity(worker['pid']), owner=identity(owner['pid']))))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume-worker', action='store_true')
    args=parser.parse_args()
    if args.resume_worker:resume_worker()
    else:main()
