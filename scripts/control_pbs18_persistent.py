"""Pause the identified evaluation rotation without dropping in-memory work."""
import json
import os
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.control_pbs_leaf_study import atomic, identity, same, utc

OUT = ROOT/'artifacts/pbs18_persistent_20261124'
QUEUE = ROOT/'artifacts/pbs_sog_learning_lab_20261121/equal_edge_allocation_20261124'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT/'pause.json'
    if path.exists():
        prior = json.loads(path.read_text())
        assert all(same(x) and identity(x['pid'])['state'] in ('T', 't') for x in prior['paused'])
        print(json.dumps(prior)); return
    q = json.loads((QUEUE/'queue.json').read_text())
    assert q['order'] == ['c2_uniform4', 'adaptive_equal_c2']
    paused = []
    record = dict(utc=utc(), queue=q,
                  status=json.loads((QUEUE/'rotation_status.json').read_text()), paused=paused)
    for key in ('owner', 'child'):
        p = q[key]
        assert same(p) and 'queue_pbs_allocation_precision.py' in ' '.join(p['command'])
        os.kill(p['pid'], signal.SIGSTOP)
        for _ in range(200):
            if identity(p['pid'])['state'] in ('T', 't'): break
            time.sleep(.025)
        else: raise RuntimeError(f"Process did not pause: {p['pid']}")
        paused.append(p); atomic(path, record)
    atomic(QUEUE/'queue.json', dict(q, stage='paused_for_18_claim_persistent_study', utc=utc()))
    atomic(QUEUE/'rotation_status.json', dict(stage='paused', reason='18-claim persistent training testbed', utc=utc()))
    print(json.dumps(record))


if __name__ == '__main__': main()
