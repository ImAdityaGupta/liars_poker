"""Pause/resume the C4 match owner and scorer without losing their RAM caches."""
import argparse
import json
import os
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.control_pbs_leaf_study import atomic, identity, same, utc
BASE = ROOT / 'artifacts/pbs_sog_learning_lab_20261121/five_search_20261124'
MATCH = BASE / 'c4_vs_hybrid152'
OUT = BASE / 'opening_attacker'


def main(resume=False):
    path = OUT / 'pause.json'
    if resume:
        rec = json.loads(path.read_text())
        if rec.get('resumed'): return
        assert all(same(p) for p in rec['paused'])
        atomic(MATCH/'owner.json', rec['original_owner'])
        atomic(MATCH/'status.json', rec['original_status'])
        for p in reversed(rec['paused']): os.kill(p['pid'], signal.SIGCONT)
        rec.update(resumed=True, resumed_utc=utc()); atomic(path, rec)
        print(json.dumps(rec)); return
    if path.exists():
        rec=json.loads(path.read_text())
        if not rec.get('resumed'):
            assert all(same(p) and identity(p['pid'])['state'] in ('T','t') for p in rec['paused'])
            print(json.dumps(rec)); return
    owner=json.loads((MATCH/'owner.json').read_text())
    assert not owner['resumed']
    a=identity(owner['owner']['pid'])
    assert a['start']==owner['owner']['start'] and 'run_pbs_c4_hybrid.py' in ' '.join(a['command'])
    os.kill(a['pid'],signal.SIGSTOP)
    for _ in range(100):
        if identity(a['pid'])['state'] in ('T','t'): break
        time.sleep(.01)
    else: raise RuntimeError('Owner did not pause')
    b=identity(owner['child']['pid'])
    assert b['start']==owner['child']['start'] and '--score' in b['command']
    os.kill(b['pid'],signal.SIGSTOP)
    for _ in range(100):
        if identity(b['pid'])['state'] in ('T','t'): break
        time.sleep(.01)
    else: raise RuntimeError('Scorer did not pause')
    assert identity(owner['worker']['pid'])['state'] in ('T','t')
    status=json.loads((MATCH/'status.json').read_text())
    rec=dict(utc=utc(),paused=[a,b],original_owner=owner,original_status=status,resumed=False)
    atomic(path,rec)
    atomic(MATCH/'owner.json',dict(owner,stage='paused_for_attacker',paused_utc=utc()))
    atomic(MATCH/'status.json',dict(stage='paused_for_attacker',utc=utc(),note='User-requested opening-attacker investigation; scores and loaded openings retained.'))
    print(json.dumps(rec))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true')
    main(p.parse_args().resume)
