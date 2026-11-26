"""User-requested refit-only queue; adopt active scoring without restarting it.

Frozen solver/manifest files stay unchanged. The superseded matched control's
opening export is removed; its small scores and provenance remain archived.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback

from scripts.control_pbs_leaf_study import atomic, identity, same, utc
from scripts.run_pbs_m_refit import ROOT, OUT, prepare, read, event

TARGETS = (16, 64, 128, 256)


def exited(saved):
    try:
        live = identity(saved['pid'])
        return live['start'] != saved['start'] or live['state'] == 'Z'
    except (OSError, IndexError):
        return True


def stop(saved):
    if not same(saved):
        return
    os.kill(saved['pid'], signal.SIGTERM)
    os.kill(saved['pid'], signal.SIGCONT)
    for _ in range(600):
        if exited(saved):
            return
        time.sleep(.05)
    raise RuntimeError('Retired process has not exited; no replacement work launched')


def counts():
    return [read(OUT/f'refit/eval_4096/n{prefix}/result.json').get('scores', {}).get(seat, {}).get('n', 0)
            for prefix in (0, 1, 2) for seat in ('P1', 'P2')]


def supervise():
    import fcntl
    prepare()
    receipt_path = OUT/'refit_only_takeover.json'
    receipt = read(receipt_path)
    if not receipt:
        owner = identity(read(OUT/'owner.json')['pid'])
        assert 'scripts.run_pbs_m_refit' in owner['command'] and '--score' not in owner['command']
        os.kill(owner['pid'], signal.SIGSTOP)
        for _ in range(200):
            if identity(owner['pid'])['state'] in ('T', 't'):
                break
            time.sleep(.01)
        else:
            raise RuntimeError('Old owner did not pause')
        worker_record = read(OUT/'worker.json')
        worker = identity(worker_record['pid'])
        assert 'scripts.run_pbs_m_refit' in worker['command']
        assert '--score' in worker['command'] and 'refit' in worker['command'], worker
        target = int(worker['command'][worker['command'].index('--games')+1])
        receipt = dict(utc=utc(), old_owner=owner, adopted=worker, adopted_target=target,
                       cancelled_arms=['control'], reason='User requested refit-only evaluations')
        atomic(receipt_path, receipt)
    stop(receipt['old_owner'])
    lock = (OUT/'owner.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    atomic(OUT/'owner.json', dict(pid=os.getpid(), utc=utc(), module=__name__))
    # Delete only the explicitly cancelled control's large playable export.
    export = OUT/'control/opening_4096'
    if export.exists():
        assert export.resolve() == OUT.resolve()/'control'/'opening_4096'
        assert not export.is_symlink()
        receipt['control_export_metadata'] = read(export/'complete.json')
        receipt['removed_bytes'] = sum(p.stat().st_size for p in export.rglob('*') if p.is_file())
        atomic(receipt_path, receipt)
        shutil.rmtree(export)
        receipt['export_removed_utc'] = utc()
        atomic(receipt_path, receipt)
    def publish(target, adopted=False):
        atomic(OUT/'queue.json', dict(stage='evaluating', arm='refit', arms=['refit'],
            cancelled_arms=['control'], games_per_panel=target, prefixes=[0,1,2],
            remaining_targets=[n for n in TARGETS if n>=target], adopted=adopted, utc=utc()))
    publish(receipt['adopted_target'], adopted=True)
    while not exited(receipt['adopted']):
        time.sleep(5)
    assert min(counts()) >= receipt['adopted_target'], 'Adopted worker stopped early; saved scores retained'
    for target in TARGETS:
        if min(counts()) >= target:
            continue
        publish(target)
        event(stage='starting_worker', arm='refit', task='score_refit', requested=target)
        with (OUT/'score_refit.log').open('a') as log:
            worker = subprocess.Popen([sys.executable, '-u', '-m', 'scripts.run_pbs_m_refit',
                '--score', 'refit', '--games', str(target)], cwd=ROOT, stdin=subprocess.DEVNULL,
                stdout=log, stderr=log)
        atomic(OUT/'worker.json', dict(pid=worker.pid, task='score_refit', utc=utc()))
        code = worker.wait()
        assert code == 0 and min(counts()) >= target, f'Refit scorer failed at {target}; saved progress retained'
    atomic(OUT/'queue.json', dict(stage='complete', arms=['refit'], cancelled_arms=['control'], utc=utc()))
    event(stage='complete', note='Refitted M scored at 256/seat/prefix; matched arm cancelled. Old queues remain paused.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--launch', action='store_true')
    args = parser.parse_args()
    if args.launch:
        with (OUT/'queue_refit_only.log').open('a') as log:
            proc = subprocess.Popen([sys.executable, '-u', '-m', 'scripts.queue_pbs_m_refit_only'],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        print(json.dumps(dict(pid=proc.pid)))
    else:
        try:
            supervise()
        except BaseException:
            event(stage='failed', error=traceback.format_exc())
            raise
