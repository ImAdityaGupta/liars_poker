"""Pause existing attacker work and inventory frozen matrix inputs."""
import json
import os
from pathlib import Path
import signal
import time
from scripts.control_pbs_leaf_study import atomic, identity, same, utc

ROOT=Path(__file__).resolve().parents[1]
LAB=ROOT/'artifacts/pbs_sog_learning_lab_20261121'
OUT=LAB/'frozen_matrix_20261126'


def pause():
    source=LAB/'gadget_regularization_20261125'
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'pause.json').exists():
        print((OUT/'pause.json').read_text());return
    owner=identity(json.loads((source/'owner.json').read_text())['pid'])
    assert 'scripts.run_pbs_gadget_regularization' in owner['command']
    os.kill(owner['pid'],signal.SIGSTOP)
    worker=identity(json.loads((source/'worker.json').read_text())['pid'])
    assert 'scripts.run_pbs_gadget_regularization' in worker['command']
    os.kill(worker['pid'],signal.SIGSTOP)
    for _ in range(100):
        if all(identity(r['pid'])['state'] in ('T','t') for r in (owner,worker)):break
        time.sleep(.05)
    else:raise RuntimeError('Pause not confirmed')
    receipt=dict(utc=utc(),owner=owner,worker=worker,
        status=json.loads((source/'status.json').read_text()),note='In-memory pause; do not resume alongside matrix scoring.')
    atomic(OUT/'pause.json',receipt);print(json.dumps(receipt))


if __name__=='__main__':
    pause()
    paths=[LAB/'five_search_20261124/openings',ROOT/'artifacts/pbs_pairwise_matrix_20261113',
        ROOT/'artifacts/pbs_matrix_extension_20261116',ROOT/'artifacts/reference_hybrid152k/average_policy']
    for path in paths:
        print(json.dumps(dict(path=str(path),exists=path.exists(),children=[p.name for p in path.iterdir()] if path.exists() else [])))
