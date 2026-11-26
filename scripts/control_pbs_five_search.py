"""Retire the CALL/M scoring owner and checkpoint its preserved learner.

No artifacts are removed. Process identity is checked before every signal.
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
sys.path.insert(0, str(ROOT))
from scripts.control_pbs_leaf_study import atomic, identity, same, utc

LAB = ROOT / 'artifacts/pbs_sog_learning_lab_20261121'
OUT = LAB / 'five_search_20261124'
OLD = LAB / 'matrix_block_d1_20261124'


def stop(saved):
    if same(saved):
        os.kill(saved['pid'], signal.SIGTERM)
        try:
            if identity(saved['pid'])['state'] in ('T', 't'):
                os.kill(saved['pid'], signal.SIGCONT)
        except OSError:
            return
        for _ in range(100):
            if not same(saved):
                return
            time.sleep(.1)
        raise RuntimeError(f"Process {saved['pid']} did not terminate")


def checkpoint():
    receipt = json.loads((OUT / 'handoff.json').read_text())
    learner = receipt['learner']
    path = Path(receipt['checkpoint'])
    before = receipt['checkpoint_mtime_ns']
    deadline = time.monotonic() + 3600
    while same(learner):
        if path.stat().st_mtime_ns != before:
            stop(learner)
            receipt.update(stage='learner_checkpointed', checkpoint_bytes=path.stat().st_size,
                           checkpoint_mtime_ns=path.stat().st_mtime_ns, utc=utc())
            atomic(OUT / 'handoff.json', receipt)
            print(json.dumps(receipt), flush=True)
            return
        if time.monotonic() > deadline:
            os.kill(learner['pid'], signal.SIGSTOP)
            raise RuntimeError('Checkpoint deadline reached; learner preserved in memory')
        time.sleep(1)
    raise RuntimeError('Learner exited before a new complete checkpoint was observed')


def pause():
    OUT.mkdir(parents=True, exist_ok=True)
    assert not (OUT / 'handoff.json').exists(), 'Already handed off; inspect receipt'
    owner = json.loads((OLD / 'ownership.json').read_text())
    queue = json.loads((OLD / 'queue.json').read_text())
    coordinator = identity(queue['pid'])
    assert 'scripts/queue_pbs_matrix_block_d1.py' in ' '.join(coordinator['command'])
    os.kill(coordinator['pid'], signal.SIGSTOP)
    for _ in range(100):
        if identity(coordinator['pid'])['state'] in ('T', 't'):
            break
        time.sleep(.01)
    else:
        raise RuntimeError('Old coordinator did not stop')
    child = queue['child']
    assert 'scripts/run_pbs_matrix_block_d1.py' in ' '.join(child['command'])
    stop(child)
    stop(coordinator)
    atomic(OLD / 'queue.json', dict(queue, stage='paused_by_user', utc=utc(),
        note='Saved scores/opening retained; ownership transferred to five_search_20261124.'))
    owner.update(retired=True, retired_utc=utc(), replacement=OUT.name)
    atomic(OLD / 'ownership.json', owner)
    learner = owner['learner']
    assert same(learner)
    command = learner['command']
    tag = command[command.index('--tag') + 1]
    path = LAB / tag / 'checkpoint.pt'
    receipt = dict(utc=utc(), stage='saving_learner_boundary', learner=learner,
                   checkpoint=str(path), checkpoint_mtime_ns=path.stat().st_mtime_ns,
                   stopped=[coordinator, child])
    atomic(OUT / 'handoff.json', receipt)
    (path.parent / 'STOP_AFTER_CYCLE').touch()
    with (OUT / 'checkpoint_handoff.log').open('a') as log:
        watch = subprocess.Popen([sys.executable, __file__, 'checkpoint'], cwd=ROOT,
            stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
    os.kill(learner['pid'], signal.SIGCONT)
    receipt['checkpoint_watcher'] = watch.pid
    atomic(OUT / 'handoff.json', receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['pause', 'checkpoint'])
    a = p.parse_args()
    pause() if a.mode == 'pause' else checkpoint()
